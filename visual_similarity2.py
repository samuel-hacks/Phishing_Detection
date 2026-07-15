import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import numpy as np
import cv2
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from playwright.sync_api import sync_playwright
import time

@dataclass
class SimilarityResult:
    reference_url: str
    global_similarity: float
    region_similarity: float
    pixel_similarity: float
    ssim_score: float
    combined_score: float
    verdict: str
    confidence: float

class ScreenshotCapture:
    
    def __init__(self, headless: bool = True, timeout: int = 30000):
        self.headless = headless
        self.timeout = timeout
    
    def capture_screenshot(
        self, 
        url: str, 
        output_path: str,
        viewport_width: int = 1920,
        viewport_height: int = 1080,
        full_page: bool = False
    ) -> bool:
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=self.headless)
                context = browser.new_context(
                    viewport={'width': viewport_width, 'height': viewport_height},
                    user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                )
                page = context.new_page()
                page.set_default_timeout(self.timeout)
                
                page.goto(url, wait_until='load')
                time.sleep(3)  
                
                page.screenshot(path=output_path, full_page=full_page)
                browser.close()
                return True
                
        except Exception as e:
            print(f"Error capturing screenshot for {url}: {str(e)}")
            return False
    
    def capture_multiple(
        self,
        urls: List[str],
        output_dir: str,
        prefix: str = "screenshot"
    ) -> List[str]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        saved_paths = []
        for i, url in enumerate(urls):
            safe_name = url.replace('https://', '').replace('http://', '')
            safe_name = safe_name.replace('/', '_').replace(':', '_')
            filename = f"{prefix}_{i}_{safe_name}.png"
            filepath = output_path / filename
            
            if self.capture_screenshot(url, str(filepath)):
                saved_paths.append(str(filepath))
        
        return saved_paths

class PixelwiseComparator:
    
    @staticmethod
    def compute_mse(image1: np.ndarray, image2: np.ndarray) -> float:
        mse = np.mean((image1.astype(float) - image2.astype(float)) ** 2)
        return mse
    
    @staticmethod
    def compute_ssim(image1: np.ndarray, image2: np.ndarray) -> float:
        if len(image1.shape) == 3:
            gray1 = cv2.cvtColor(image1, cv2.COLOR_RGB2GRAY)
        else:
            gray1 = image1
            
        if len(image2.shape) == 3:
            gray2 = cv2.cvtColor(image2, cv2.COLOR_RGB2GRAY)
        else:
            gray2 = image2
        
        mu1 = cv2.GaussianBlur(gray1, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(gray2, (11, 11), 1.5)
        
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = cv2.GaussianBlur(gray1 ** 2, (11, 11), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(gray2 ** 2, (11, 11), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(gray1 * gray2, (11, 11), 1.5) - mu1_mu2
        
        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2
        
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        ssim_score = float(np.mean(ssim_map))
        return max(0.0, min(1.0, ssim_score))
    
    @staticmethod
    def compute_histogram_similarity(
        image1: np.ndarray, 
        image2: np.ndarray
    ) -> float:
        hist1 = cv2.calcHist([image1], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        hist2 = cv2.calcHist([image2], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        
        hist1 = cv2.normalize(hist1, hist1).flatten()
        hist2 = cv2.normalize(hist2, hist2).flatten()
        
        correlation = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        return float(correlation)
    
    def compare(
        self, 
        image1_path: str, 
        image2_path: str
    ) -> Dict[str, float]:
        img1 = cv2.imread(image1_path)
        img2 = cv2.imread(image2_path)
        
        if img1.shape != img2.shape:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
        
        mse = self.compute_mse(img1, img2)
        ssim = self.compute_ssim(img1, img2)
        hist_sim = self.compute_histogram_similarity(img1, img2)
        
        max_mse = 255.0 ** 2
        normalized_mse = 1.0 - min(mse / max_mse, 1.0)
        hist_sim = max(0.0, min(1.0, hist_sim))
        
        return {
            'mse': mse,
            'mse_normalized': normalized_mse,
            'ssim': ssim,
            'histogram_similarity': hist_sim,
            'pixel_similarity': (normalized_mse + ssim + hist_sim) / 3.0
        }

class DINOv2Comparator:
    
    def __init__(self, model_name: str = "facebook/dinov2-base"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
    
    @torch.no_grad()
    def extract_features(
        self, 
        image_path: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs, output_hidden_states=True)
        
        cls_token = outputs.last_hidden_state[:, 0, :]
        patch_tokens = outputs.last_hidden_state[:, 1:, :]
        
        return cls_token, patch_tokens
    
    def compute_global_similarity(
        self, 
        image1_path: str, 
        image2_path: str
    ) -> float:
        cls1, _ = self.extract_features(image1_path)
        cls2, _ = self.extract_features(image2_path)
        
        similarity = F.cosine_similarity(cls1, cls2).item()
        return (similarity + 1) / 2
    
    def compute_region_similarity(
        self,
        image1_path: str,
        image2_path: str,
        top_k_patches: int = 50
    ) -> Dict[str, float]:
        _, patches1 = self.extract_features(image1_path)
        _, patches2 = self.extract_features(image2_path)
        
        attention1 = torch.norm(patches1, dim=-1)
        attention2 = torch.norm(patches2, dim=-1)
        
        top_k = min(top_k_patches, patches1.size(1))
        _, top_idx1 = torch.topk(attention1.squeeze(), top_k)
        _, top_idx2 = torch.topk(attention2.squeeze(), top_k)
        
        important_patches1 = patches1.squeeze()[top_idx1]
        important_patches2 = patches2.squeeze()[top_idx2]
        
        global_region_sim = F.cosine_similarity(
            important_patches1.mean(dim=0, keepdim=True),
            important_patches2.mean(dim=0, keepdim=True)
        ).item()
        
        pairwise_sim = F.cosine_similarity(
            important_patches1.unsqueeze(1),
            important_patches2.unsqueeze(0),
            dim=-1
        )
        max_similarity = pairwise_sim.max(dim=1)[0].mean().item()
        
        global_region_sim = (global_region_sim + 1) / 2
        max_similarity = (max_similarity + 1) / 2
        
        return {
            'global_region_similarity': global_region_sim,
            'max_patch_similarity': max_similarity,
            'region_similarity': (global_region_sim + max_similarity) / 2
        }
    
    def visualize_attention(
        self,
        image_path: str,
        output_path: Optional[str] = None
    ) -> np.ndarray:
        image = Image.open(image_path).convert("RGB")
        _, patch_tokens = self.extract_features(image_path)
        
        attention = torch.norm(patch_tokens.squeeze(), dim=-1)
        grid_size = int(np.sqrt(attention.shape[0]))
        attention_map = attention[:grid_size**2].reshape(grid_size, grid_size).cpu().numpy()
        
        img_array = np.array(image)
        h, w = img_array.shape[:2]
        attention_resized = cv2.resize(attention_map, (w, h))
        
        attention_normalized = (attention_resized - attention_resized.min()) / \
                              (attention_resized.max() - attention_resized.min())
        heatmap = cv2.applyColorMap(
            (attention_normalized * 255).astype(np.uint8), 
            cv2.COLORMAP_JET
        )
        
        overlay = cv2.addWeighted(img_array, 0.6, heatmap, 0.4, 0)
        
        if output_path:
            cv2.imwrite(output_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        
        return overlay

class VisualPhishingDetector:
    
    def __init__(
        self,
        model_name: str = "facebook/dinov2-base",
        dinov2_weight: float = 0.7,
        pixel_weight: float = 0.3
    ):
        self.dinov2 = DINOv2Comparator(model_name)
        self.pixel = PixelwiseComparator()
        self.screenshot = ScreenshotCapture()
        
        total = dinov2_weight + pixel_weight
        self.dinov2_weight = dinov2_weight / total
        self.pixel_weight = pixel_weight / total
    
    def compare_screenshots_dinov2(
        self,
        suspicious_path: str,
        reference_path: str,
        reference_url: str = "unknown"
    ) -> SimilarityResult:
        global_sim = self.dinov2.compute_global_similarity(
            suspicious_path, 
            reference_path
        )
        region_metrics = self.dinov2.compute_region_similarity(
            suspicious_path,
            reference_path
        )
        
        combined_score = region_metrics['region_similarity']
        
        if combined_score >= 0.85:
            verdict = "MATCHES_LEGITIMATE"
            confidence = combined_score
        elif combined_score >= 0.70:
            verdict = "POTENTIAL_PHISHING"
            confidence = combined_score
        else:
            verdict = "LIKELY_SAFE"
            confidence = 1.0 - combined_score
        
        return SimilarityResult(
            reference_url=reference_url,
            global_similarity=global_sim,
            region_similarity=region_metrics['region_similarity'],
            pixel_similarity=0.0,
            ssim_score=0.0,
            combined_score=combined_score,
            verdict=verdict,
            confidence=confidence
        )
    
    def compare_screenshots_pixelwise(
        self,
        suspicious_path: str,
        reference_path: str,
        reference_url: str = "unknown"
    ) -> SimilarityResult:
        pixel_metrics = self.pixel.compare(suspicious_path, reference_path)
        combined_score = pixel_metrics['pixel_similarity']
        
        if combined_score >= 0.85:
            verdict = "MATCHES_LEGITIMATE"
            confidence = combined_score
        elif combined_score >= 0.70:
            verdict = "POTENTIAL_PHISHING"
            confidence = combined_score
        else:
            verdict = "LIKELY_SAFE"
            confidence = 1.0 - combined_score
        
        return SimilarityResult(
            reference_url=reference_url,
            global_similarity=0.0,
            region_similarity=0.0,
            pixel_similarity=pixel_metrics['pixel_similarity'],
            ssim_score=pixel_metrics['ssim'],
            combined_score=combined_score,
            verdict=verdict,
            confidence=confidence
        )
    
    def compare_screenshots(
        self,
        suspicious_path: str,
        reference_path: str,
        reference_url: str = "unknown"
    ) -> SimilarityResult:
        global_sim = self.dinov2.compute_global_similarity(
            suspicious_path, 
            reference_path
        )
        region_metrics = self.dinov2.compute_region_similarity(
            suspicious_path,
            reference_path
        )
        
        pixel_metrics = self.pixel.compare(suspicious_path, reference_path)
        
        combined_score = (
            self.dinov2_weight * region_metrics['region_similarity'] +
            self.pixel_weight * pixel_metrics['pixel_similarity']
        )
        
        if combined_score >= 0.85:
            verdict = "MATCHES_LEGITIMATE"
            confidence = combined_score
        elif combined_score >= 0.70:
            verdict = "POTENTIAL_PHISHING"
            confidence = combined_score
        else:
            verdict = "LIKELY_SAFE"
            confidence = 1.0 - combined_score
        
        return SimilarityResult(
            reference_url=reference_url,
            global_similarity=global_sim,
            region_similarity=region_metrics['region_similarity'],
            pixel_similarity=pixel_metrics['pixel_similarity'],
            ssim_score=pixel_metrics['ssim'],
            combined_score=combined_score,
            verdict=verdict,
            confidence=confidence
        )
    
    def compare_with_database(
        self,
        suspicious_screenshot: str,
        legitimate_screenshots: List[str],
        legitimate_urls: Optional[List[str]] = None,
        threshold: float = 0.85
    ) -> Dict[str, any]:
        if legitimate_urls is None:
            legitimate_urls = [f"reference_{i}" for i in range(len(legitimate_screenshots))]
        
        results = []
        for screenshot, url in zip(legitimate_screenshots, legitimate_urls):
            result = self.compare_screenshots(
                suspicious_screenshot,
                screenshot,
                url
            )
            results.append(result)
        
        best_match = max(results, key=lambda x: x.combined_score)
        is_matching_legitimate = best_match.combined_score >= threshold
        
        return {
            'verdict': 'MATCHES_LEGITIMATE' if is_matching_legitimate else 'LIKELY_SAFE',
            'confidence': best_match.confidence,
            'best_match': {
                'url': best_match.reference_url,
                'combined_score': best_match.combined_score,
                'semantic_similarity': best_match.region_similarity,
                'pixel_similarity': best_match.pixel_similarity,
                'ssim': best_match.ssim_score
            },
            'all_comparisons': [
                {
                    'url': r.reference_url,
                    'combined_score': r.combined_score,
                    'verdict': r.verdict
                }
                for r in results
            ],
            'top_matches': sorted(
                results, 
                key=lambda x: x.combined_score, 
                reverse=True
            )[:5]
        }
    
    def detect_from_url(
        self,
        suspicious_url: str,
        legitimate_urls: List[str],
        screenshot_dir: str = "./screenshots"
    ) -> Dict[str, any]:
        screenshot_path = Path(screenshot_dir)
        screenshot_path.mkdir(parents=True, exist_ok=True)
        
        suspicious_file = screenshot_path / "suspicious.png"
        if not self.screenshot.capture_screenshot(suspicious_url, str(suspicious_file)):
            return {'error': 'Failed to capture suspicious screenshot'}
        
        legit_files = []
        for i, url in enumerate(legitimate_urls):
            legit_file = screenshot_path / f"legitimate_{i}.png"
            if not legit_file.exists():
                self.screenshot.capture_screenshot(url, str(legit_file))
            if legit_file.exists():
                legit_files.append(str(legit_file))
        
        return self.compare_with_database(
            str(suspicious_file),
            legit_files,
            legitimate_urls
        )

if __name__ == "__main__":
    print("Initializing Visual Phishing Detector...")
    detector = VisualPhishingDetector(
        model_name="facebook/dinov2-base",
        dinov2_weight=0.7,
        pixel_weight=0.3
    )
    
    print("\nCapturing screenshots and comparing...")
    print("=" * 80)
    
    sbi_url = "https://sbi.co.in/"
    icici_url = "https://www.icicibank.com/"
    
    screenshot_dir = "./screenshots"
    Path(screenshot_dir).mkdir(parents=True, exist_ok=True)
    
    capturer = ScreenshotCapture()
    
    print(f"\n1. Capturing SBI Bank screenshot...")
    sbi_screenshot = f"{screenshot_dir}/sbi_bank.png"
    sbi_success = capturer.capture_screenshot(sbi_url, sbi_screenshot)
    if sbi_success:
        print(f"   Saved to: {sbi_screenshot}")
    else:
        print(f"   Failed to capture SBI Bank")
    
    print(f"\n2. Capturing ICICI Bank screenshot...")
    icici_screenshot = f"{screenshot_dir}/icici_bank.png"
    icici_success = capturer.capture_screenshot(icici_url, icici_screenshot)
    if icici_success:
        print(f"   Saved to: {icici_screenshot}")
    else:
        print(f"   Failed to capture ICICI Bank")
    
    if sbi_success:
        print("\n" + "=" * 80)
        print("COMPARISON 1: SBI Bank vs SBI Bank (Same website)")
        print("=" * 80)
        
        print("\n--- Using Combined Method ---")
        result_combined = detector.compare_screenshots(
            sbi_screenshot,
            sbi_screenshot,
            reference_url=sbi_url
        )
        print(f"Reference URL:        {result_combined.reference_url}")
        print(f"Combined Score:       {result_combined.combined_score:.4f}")
        print(f"Verdict:              {result_combined.verdict}")
    
    if sbi_success and icici_success:
        print("\n" + "=" * 80)
        print("COMPARISON 2: SBI Bank vs ICICI Bank (Different websites)")
        print("=" * 80)
        
        print("\n--- Using DINOv2 Only ---")
        result_dinov2 = detector.compare_screenshots_dinov2(
            sbi_screenshot,
            icici_screenshot,
            reference_url=icici_url
        )
        print(f"Reference URL:        {result_dinov2.reference_url}")
        print(f"Global Similarity:    {result_dinov2.global_similarity:.4f}")
        print(f"Region Similarity:    {result_dinov2.region_similarity:.4f}")
        print(f"Combined Score:       {result_dinov2.combined_score:.4f}")
        print(f"Verdict:              {result_dinov2.verdict}")
        print(f"Confidence:           {result_dinov2.confidence:.2%}")
    else:
        print("\n" + "=" * 80)
        print("COMPARISON 2 Skipped: One or both screenshots could not be captured.")
        print("=" * 80)