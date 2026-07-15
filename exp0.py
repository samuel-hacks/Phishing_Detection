import sys
import os
import time
import csv
import random
import textwrap
import asyncio
import dataclasses
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import numpy as np
import cv2
from playwright.sync_api import sync_playwright, Page, Browser
from playwright.async_api import async_playwright

REPO_ROOT = Path(__file__).parent
DATASET_PATH = REPO_ROOT / "combined_dataset.csv"
SCREENSHOT_DIR = REPO_ROOT / "exp0_screenshots"
DOM_TREE_DIR = REPO_ROOT / "exp0_dom_trees"
REPORT_PATH = REPO_ROOT / "experiment_0_report.txt"
SCREENSHOT_DIR.mkdir(exist_ok=True)
DOM_TREE_DIR.mkdir(exist_ok=True)

N_PER_CLASS = 5
CRAWL_TIMEOUT = 20
RENDER_JS = False
RANDOM_SEED = 42

sys.path.insert(0, str(REPO_ROOT))
random.seed(RANDOM_SEED)


@dataclasses.dataclass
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
                    ignore_https_errors=True,
                )
                page = context.new_page()
                page.set_default_timeout(self.timeout)

                page.goto(url, wait_until='domcontentloaded')

                page.wait_for_load_state('domcontentloaded')
                time.sleep(2)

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

        gray1 = gray1.astype(np.float32)
        gray2 = gray2.astype(np.float32)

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


def safe_filename(url: str) -> str:
    return (url.replace("https://", "").replace("http://", "")
               .replace("/", "_").replace(":", "_").strip("_"))[:80]

def hdr(title: str):
    print()
    print("="*70)
    print(f"  {title}")
    print("="*70)

def step(msg: str):
    print(f"\n  >>> {msg}")

def load_dataset(path: Path, n: int) -> Dict[str, List[str]]:
    hdr("STEP 0 LOADING DATASET")

    if not path.exists():
        print(f"\n  [ERROR] Not found: {path}")
        sys.exit(1)

    phishing, suspected = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            url = row.get("url", "").strip()
            label = row.get("label", "").strip().lower()
            if not url: continue
            if label == "phishing": phishing.append(url)
            elif label == "suspected": suspected.append(url)

    print(f"\n  phishing  : {len(phishing):,}")
    print(f"  suspected : {len(suspected):,}")

    random.shuffle(phishing)
    random.shuffle(suspected)
    sph = phishing[:n]
    ssu = suspected[:n]

    print(f"\n  Sampled phishing ({len(sph)}):")
    for u in sph: print(f"    {u}")
    print(f"\n  Sampled suspected ({len(ssu)}):")
    for u in ssu: print(f"    {u}")

    return {"phishing": sph, "suspected": ssu}

def run_dom_module(all_urls: List[str], labels: Dict[str, str]) -> Dict:
    hdr("STEP 1 DOM MODULE")

    try:
        from crawl4ai import AsyncWebCrawler
        from bs4 import BeautifulSoup
        from dom_tree_builder import DOMTreeBuilder, DOMTreeComparator
    except ImportError as e:
        print(f"\n  [ERROR] {e}")
        return {}

    results = {}

    async def crawl_all():
        async with AsyncWebCrawler(verbose=False) as crawler:
            for url in all_urls:
                label = labels.get(url, "unknown")
                step(f"[{label.upper()}] {url}")
                t0 = time.time()

                try:
                    if RENDER_JS:
                        coro = crawler.arun(
                            url=url,
                            js_code=["await new Promise(r=>setTimeout(r,500));"],
                            wait_for="body",
                            delay_before_return_html=1.0,
                        )
                    else:
                        coro = crawler.arun(url=url)

                    result = await asyncio.wait_for(coro, timeout=CRAWL_TIMEOUT)
                    html_content = result.html or ""

                except asyncio.TimeoutError:
                    elapsed = time.time() - t0
                    print(f"     [TIMEOUT after {elapsed:.0f}s URL skipped]")
                    results[url] = {"error": f"Timeout after {CRAWL_TIMEOUT}s",
                                    "label": label}
                    continue
                except Exception as e:
                    elapsed = time.time() - t0
                    msg = str(e).split("\n")[0][:120]
                    print(f"     [FAILED in {elapsed:.1f}s] {msg}")
                    results[url] = {"error": msg, "label": label}
                    continue

                elapsed = time.time() - t0

                builder = DOMTreeBuilder()
                soup = BeautifulSoup(html_content, "html.parser")
                builder.soup = soup
                builder._build_node(
                    soup.html if soup.html else soup,
                    parent_id=None, depth=0
                )
                tree = [dataclasses.asdict(n) for n in builder.dom_array]

                features = builder.extract_all_html_features()
                dom_stats = builder.extract_statistical_features()

                if len(tree) <= 1:
                    print(f"     [SKIP] Only {len(tree)} node(s) page likely blocked"
                          f" or empty (crawl took {elapsed:.1f}s)")
                    results[url] = {"error": "Empty page (bot-blocked or DNS fail)",
                                    "label": label}
                    continue

                print(f"     Nodes          : {len(tree)}")
                print(f"     Crawl time     : {elapsed:.1f}s")
                print(f"     max_dom_depth  : {dom_stats['max_dom_depth']}")
                print(f"     avg_dom_depth  : {dom_stats['avg_dom_depth']:.2f}")
                print(f"     dom_complexity : {dom_stats['dom_complexity']:.1f}")
                print(f"     leaf_ratio     : {dom_stats['leaf_node_ratio']:.3f}")
                print(f"     num_forms      : {features['num_forms']}")
                print(f"     num_inputs     : {features['num_inputs']}")
                print(f"     num_password   : {features['num_password_fields']}")
                print(f"     num_scripts    : {features['num_scripts']}")
                print(f"     num_iframes    : {features['num_iframes']}")
                print(f"     num_links      : {features['num_links']}")
                print(f"     ext_link_ratio : {features['external_link_ratio']:.3f}")
                print(f"     suspicious_kw  : {features['suspicious_keyword_count']}/10")
                print(f"     hidden_elems   : {features['num_hidden_elements']}")
                print(f"     num_tags       : {features['num_tags']}")

                try:
                    tp = DOM_TREE_DIR / f"{label}_{safe_filename(url)}.json"
                    builder.save_tree(str(tp))
                except Exception:
                    pass

                results[url] = {
                    "label":     label,
                    "tree":      tree,
                    "features":  features,
                    "dom_stats": dom_stats,
                    "node_count": len(tree),
                    "elapsed":   elapsed,
                }

    try:
        asyncio.run(crawl_all())
    except KeyboardInterrupt:
        print("\n\n  [Ctrl+C caught saving results collected so far]")

    comparisons = []
    ok = [u for u, v in results.items() if "tree" in v]
    ph_ok = [u for u in ok if results[u]["label"] == "phishing"]
    su_ok = [u for u in ok if results[u]["label"] == "suspected"]

    if ph_ok and su_ok:
        step("DOM tree comparisons: phishing vs suspected")
        for pu in ph_ok[:2]:
            for su in su_ok[:2]:
                try:
                    m = DOMTreeComparator.compare_structure(
                        results[pu]["tree"], results[su]["tree"]
                    )
                    print(f"\n     PHISHING  {pu}")
                    print(f"     SUSPECTED {su}")
                    print(f"       Nodes : {m['tree1_nodes']} vs {m['tree2_nodes']}")
                    print(f"       Depth : {m['max_depth_tree1']} vs {m['max_depth_tree2']}")
                    comparisons.append({"phishing": pu, "suspected": su, "metrics": m})
                except Exception as e:
                    print(f"     [compare error] {e}")

    results["_comparisons"] = comparisons
    return results

def run_visual_module(phishing_urls: List[str], suspected_urls: List[str]) -> Dict:
    hdr("STEP 2 VISUAL MODULE")

    step("Capturing screenshots (Playwright headless Chromium)")
    capturer = ScreenshotCapture(headless=True, timeout=20000)

    def capture_group(urls, tag):
        paths = {}
        for url in urls:
            fpath = SCREENSHOT_DIR / f"{tag}_{safe_filename(url)}.png"
            print(f"     [{tag}] {url[:70]}    ", end="", flush=True)
            try:
                ok = capturer.capture_screenshot(url, str(fpath))
                print("OK" if ok else "FAILED")
                if ok: paths[url] = str(fpath)
            except Exception as e:
                print(f"ERROR: {str(e)[:60]}")
        return paths

    phish_shots = capture_group(phishing_urls, "phishing")
    suspected_shots = capture_group(suspected_urls, "suspected")

    if not phish_shots or not suspected_shots:
        print("\n  [SKIP] Not enough screenshots captured.")
        return {}

    step("Loading VisualPhishingDetector (DINOv2 + Pixel)")
    print("     First run downloads facebook/dinov2-base (~330 MB) please wait.")
    try:
        detector = VisualPhishingDetector(
            model_name="facebook/dinov2-base",
            dinov2_weight=0.7, pixel_weight=0.3,
        )
    except Exception as e:
        print(f"     [ERROR] {e}")
        return {}

    legit_paths = list(suspected_shots.values())
    legit_url_list = list(suspected_shots.keys())
    all_results = {}

    for phish_url, phish_path in phish_shots.items():
        step(f"Analysing phishing: {phish_url[:70]}")

        for legit_url, legit_path in suspected_shots.items():
            print(f"\n      vs suspected: {legit_url[:60]} ")
            key = f"{phish_url}__vs__{legit_url}"
            entry = {"phishing_url": phish_url, "legit_url": legit_url}

            for method, fn in [
                ("dinov2", lambda p=phish_path, l=legit_path, u=legit_url: detector.compare_screenshots_dinov2(p, l, u)),
                ("pixel", lambda p=phish_path, l=legit_path, u=legit_url: detector.compare_screenshots_pixelwise(p, l, u)),
                ("combined", lambda p=phish_path, l=legit_path, u=legit_url: detector.compare_screenshots(p, l, u)),
            ]:
                try:
                    r = fn()
                    if method == "dinov2":
                        print(f"       [DINOv2]   global={r.global_similarity:.4f} "
                              f"region={r.region_similarity:.4f} "
                              f" {r.verdict} ({r.confidence:.1%})")
                        entry["dinov2"] = {"global_similarity": r.global_similarity,
                                           "region_similarity": r.region_similarity,
                                           "verdict": r.verdict,
                                           "confidence": r.confidence}
                    elif method == "pixel":
                        print(f"       [Pixel]    pixel={r.pixel_similarity:.4f} "
                              f"ssim={r.ssim_score:.4f} "
                              f" {r.verdict} ({r.confidence:.1%})")
                        entry["pixel"] = {"pixel_similarity": r.pixel_similarity,
                                          "ssim": r.ssim_score,
                                          "verdict": r.verdict,
                                          "confidence": r.confidence}
                    else:
                        print(f"       [Combined] score={r.combined_score:.4f} "
                              f" {r.verdict} ({r.confidence:.1%})")
                        entry["combined"] = {"score": r.combined_score,
                                             "verdict": r.verdict,
                                             "confidence": r.confidence}
                except Exception as e:
                    print(f"       [{method.upper()}] ERROR: {str(e)[:60]}")
                    entry[method] = None

            all_results[key] = entry

        try:
            db = detector.compare_with_database(
                phish_path, legit_paths, legit_url_list, threshold=0.85
            )
            print(f"\n     Database verdict : {db['verdict']}")
            print(f"     Best match       : {db['best_match']['url'][:60]}")
            print(f"     Best score       : {db['best_match']['combined_score']:.4f}")
            all_results[f"{phish_url}__DATABASE"] = db
        except Exception as e:
            print(f"     [DATABASE ERROR] {e}")

    return all_results

DOM_FEATURES = [
    ("num_tags", "Total HTML tags on the page"),
    ("num_forms", "<form> elements"),
    ("num_inputs", "<input> elements"),
    ("num_password_fields", "Password-type inputs"),
    ("num_scripts", "<script> tags"),
    ("num_iframes", "<iframe> elements"),
    ("num_images", "<img> elements"),
    ("num_divs", "<div> elements"),
    ("num_links", "Total <a href> anchor links"),
    ("num_external_links", "Links pointing to other domains"),
    ("external_link_ratio", "external_links / total_links"),
    ("suspicious_keyword_count", "Count of suspicious words"),
    ("has_meta_description", "1 if <meta name='description'> exists"),
    ("has_meta_keywords", "1 if <meta name='keywords'> exists"),
    ("title_length", "Char length of <title>"),
    ("num_hidden_elements", "display:none / visibility:hidden elements"),
    ("max_dom_depth", "Deepest nesting level in the HTML tree"),
    ("avg_dom_depth", "Average depth across all nodes"),
    ("dom_balance", "Std deviation of node depths"),
    ("leaf_node_ratio", "Proportion of nodes with no children"),
    ("avg_children_per_node", "Average child count per node"),
    ("dom_complexity", "(total_nodes * max_depth) / (depth_std + 1)"),
]

VISUAL_METHODS = [
    ("DINOv2 Semantic", "DINOv2 evaluation"),
    ("Pixel-wise", "Pixel-wise evaluation"),
    ("Combined Score", "Combined evaluation"),
]

def write_report(dom_results, visual_results, dataset_sample):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = []

    def h1(t): lines.extend(["", "="*70, f"  {t}", "="*70])
    def h2(t): lines.extend(["", f"   {t} "])
    def row(label, val, ind=4):
        lines.append(f"{' '*ind}{label:<42} {val}")

    lines += ["="*70,
              "  EXPERIMENT 0 BASELINE REPORT",
              "  DOM Module + Visual Module",
              f"  Generated : {now}",
              "="*70]

    h1("SECTION 0 DATASET SAMPLE")
    h2("Phishing URLs crawled")
    for u in dataset_sample.get("phishing", []): lines.append(f"    {u}")
    h2("Suspected URLs crawled")
    for u in dataset_sample.get("suspected", []): lines.append(f"    {u}")

    h1(f"SECTION 1 FEATURE CATALOGUE")
    lines.append(f"\n  DOM Features ({len(DOM_FEATURES)} total)")
    lines.append(f"  {'':<4} {'Feature Name':<30} Description")
    for i, (name, desc) in enumerate(DOM_FEATURES, 1):
        w = textwrap.wrap(desc, 42)
        lines.append(f"  {i:<4} {name:<30} {w[0]}")
        for x in w[1:]: lines.append(f"  {'':<4} {'':<30} {x}")
    lines.append(f"\n  Visual Comparison Methods")
    for i, (name, desc) in enumerate(VISUAL_METHODS, 1):
        lines.append(f"\n  {i}. {name}")
        for w in textwrap.wrap(desc, 65): lines.append(f"       {w}")

    h1("SECTION 2 DOM MODULE RESULTS")
    ok_urls = [u for u, v in dom_results.items() if u != "_comparisons" and "features" in v]
    fail_urls = [u for u, v in dom_results.items() if u != "_comparisons" and "error" in v]

    lines.append(f"\n  Successful crawls : {len(ok_urls)}")
    lines.append(f"  Failed / skipped  : {len(fail_urls)}")

    if fail_urls:
        h2("Skipped URLs")
        for u in fail_urls:
            lines.append(f"    {u}")
            lines.append(f"      Reason: {dom_results[u]['error'][:90]}")

    for url in ok_urls:
        d = dom_results[url]
        f = d["features"]
        s = d["dom_stats"]
        h2(f"[{d['label'].upper()}]  {url}")
        row("Nodes in DOM tree", d["node_count"])
        row("Crawl time (s)", f"{d['elapsed']:.1f}")
        lines.append("")
        lines.append("    Structural:")
        for fn in ["max_dom_depth", "avg_dom_depth", "dom_balance",
                   "leaf_node_ratio", "avg_children_per_node", "dom_complexity"]:
            v = s.get(fn, f.get(fn, "N/A"))
            row(f"  {fn}", f"{v:.3f}" if isinstance(v, float) else v)
        lines.append("")
        lines.append("    HTML Content:")
        for fn in ["num_tags", "num_forms", "num_inputs", "num_password_fields",
                   "num_scripts", "num_iframes", "num_images", "num_divs",
                   "num_links", "num_external_links", "external_link_ratio",
                   "suspicious_keyword_count", "num_hidden_elements",
                   "has_meta_description", "has_meta_keywords", "title_length"]:
            v = f.get(fn, "N/A")
            row(f"  {fn}", f"{v:.3f}" if isinstance(v, float) else v)

    comps = dom_results.get("_comparisons", [])
    if comps:
        h2("Tree Comparisons")
        for c in comps:
            m = c["metrics"]
            lines.append(f"\n    PHISHING  {c['phishing']}")
            lines.append(f"    SUSPECTED {c['suspected']}")
            row("  Nodes (ph / su)", f"{m['tree1_nodes']} / {m['tree2_nodes']}")
            row("  Node difference", m["size_difference"])
            row("  Max depth (ph / su)", f"{m['max_depth_tree1']} / {m['max_depth_tree2']}")

    h1("SECTION 3 VISUAL MODULE RESULTS")
    if not visual_results:
        lines.append("\n  No visual results.")
    else:
        pair_keys = [k for k in visual_results if "__DATABASE" not in k]
        db_keys = [k for k in visual_results if "__DATABASE" in k]
        for key in pair_keys:
            d = visual_results[key]
            h2(f"PHISHING  {d['phishing_url']}")
            lines.append(f"    vs SUSPECTED  {d['legit_url']}")
            for method_key, label in [("dinov2", "DINOv2"), ("pixel", "Pixel-wise"), ("combined", "Combined")]:
                mv = d.get(method_key)
                if not mv: continue
                lines.append(f"\n    {label}:")
                for k, v in mv.items():
                    row(f"  {k}", f"{v:.4f}" if isinstance(v, float) else v)
        for key in db_keys:
            phish_url = key.replace("__DATABASE", "")
            d = visual_results[key]
            h2(f"DATABASE RESULT  {phish_url}")
            row("  Overall verdict", d.get("verdict", "N/A"))
            bm = d.get("best_match", {})
            row("  Best matching site", bm.get("url", "N/A")[:60])
            row("  Best score", f"{bm.get('combined_score', 0):.4f}")

    h1("END OF EXPERIMENT 0 REPORT")

    text = "\n".join(lines)
    with open(REPORT_PATH, "w", encoding="utf-8") as fp:
        fp.write(text)
    print(f"\n  Report written  {REPORT_PATH}")
    return text

def main():
    print()
    print("="*70)
    print("  EXPERIMENT 0")
    print("="*70)
    print(f"  Dataset      : {DATASET_PATH}")
    print(f"  N per class  : {N_PER_CLASS}")
    print(f"  Crawl timeout: {CRAWL_TIMEOUT}s")
    print(f"  Render JS    : {RENDER_JS}")

    dataset_sample = load_dataset(DATASET_PATH, N_PER_CLASS)
    phishing_urls = dataset_sample["phishing"]
    suspected_urls = dataset_sample["suspected"]
    all_urls = phishing_urls + suspected_urls
    labels = {u: "phishing" for u in phishing_urls}
    labels.update({u: "suspected" for u in suspected_urls})

    dom_results = run_dom_module(all_urls, labels)

    ok_phishing = [u for u in phishing_urls if u in dom_results and "tree" in dom_results[u]]
    ok_suspected = [u for u in suspected_urls if u in dom_results and "tree" in dom_results[u]]
    visual_results = run_visual_module(ok_phishing, ok_suspected)

    hdr("STEP 3 WRITING REPORT")
    write_report(dom_results, visual_results, dataset_sample)

    print()
    print("="*70)
    print("  EXPERIMENT 0 COMPLETE")
    print(f"  Report      : {REPORT_PATH}")
    print(f"  DOM trees   : {DOM_TREE_DIR}/")
    print(f"  Screenshots : {SCREENSHOT_DIR}/")
    print("="*70)

if __name__ == "__main__":
    main()