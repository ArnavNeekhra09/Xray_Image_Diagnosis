import os, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as nnF, torchvision
from PIL import Image
from torchvision import transforms as T
from transformers import AutoTokenizer, AutoModel
import gradio as gr

# ---------------- settings ----------------
HERE    = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "full_best.pt")      # your pretrained model
CLS_PT  = os.path.join(HERE, "classifier_head_crop.pt")  # small pneumonia classifier (linear probe)
DATA    = os.path.join(HERE, "data")              # has resized/, train.csv, val.csv
CACHE   = os.path.join(HERE, "cache"); os.makedirs(CACHE, exist_ok=True)
BERT    = "emilyalsentzer/Bio_ClinicalBERT"
ALL_IMAGES = False      # False = 1 image per study (faster). True = every image.
DEV     = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV)

# ---------------- model (same as training) ----------------
class ConVIRT(nn.Module):
    def __init__(self, d=512):
        super().__init__()
        r = torchvision.models.resnet50(weights=None); r.fc = nn.Identity()
        self.fv = r
        self.fu = AutoModel.from_pretrained(BERT)
        self.gv = nn.Sequential(nn.Linear(2048, 2048), nn.ReLU(), nn.Linear(2048, d))
        self.gu = nn.Sequential(nn.Linear(768, 768), nn.ReLU(), nn.Linear(768, d))
    def text_feat(self, ids, mask):
        out = self.fu(input_ids=ids, attention_mask=mask).last_hidden_state
        out = out.masked_fill(~mask.bool().unsqueeze(-1), -1e4)
        return out.max(dim=1).values

tok = AutoTokenizer.from_pretrained(BERT)
model = ConVIRT()
model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
model = model.to(DEV).eval()
print("model loaded")

plain = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                   T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

crop80 = T.Compose([T.Resize((224, 224)), T.CenterCrop(180), T.Resize((224, 224)), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

@torch.no_grad()
def enc_pil(imgs):
    """list of PIL images -> (2048-d features, 512-d unit vectors)"""
    H, V = [], []
    for i in range(0, len(imgs), 32):
        x = torch.stack([plain(p.convert("RGB")) for p in imgs[i:i+32]]).to(DEV)
        h = model.fv(x); v = model.gv(h)
        H.append(h.float().cpu()); V.append(nnF.normalize(v.float(), dim=-1).cpu())
    return torch.cat(H).numpy(), torch.cat(V).numpy()

@torch.no_grad()
def enc_text(texts):
    t = tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(DEV)
    u = model.gu(model.text_feat(t["input_ids"], t["attention_mask"]))
    return nnF.normalize(u.float(), dim=-1).cpu().numpy()

# ---------------- build (or load) the search index ----------------
def load_index():
    f = os.path.join(CACHE, "index_all.npz" if ALL_IMAGES else "index.npz")
    if os.path.exists(f):
        z = np.load(f)
        return z["H"], z["V"], z["paths"].tolist(), z["caps"].tolist()
    df = pd.concat([pd.read_csv(os.path.join(DATA, n)).fillna("") for n in ("train.csv", "val.csv")])
    paths, caps = [], []
    for _, r in df.iterrows():
        names = r["images"].split("|")
        for n in (names if ALL_IMAGES else names[:1]):
            p = os.path.join(DATA, "resized", n)
            if os.path.exists(p):
                paths.append(p); caps.append((r["impression"] or r["findings"] or "")[:110])
    print(f"first run: encoding {len(paths)} images (cached afterwards)...")
    H, V = [], []
    for i in range(0, len(paths), 256):
        h, v = enc_pil([Image.open(p) for p in paths[i:i+256]]); H.append(h); V.append(v)
        print(f"  {min(i+256, len(paths))}/{len(paths)}")
    H, V = np.concatenate(H), np.concatenate(V)
    H = H / np.linalg.norm(H, axis=1, keepdims=True)          # unit length -> dot = cosine
    np.savez(f, H=H, V=V, paths=np.array(paths), caps=np.array(caps))
    return H, V, paths, caps

H, V, PATHS, CAPS = load_index()
print("index ready:", len(PATHS), "images")

# ---------------- the two searches ----------------
def image_to_image(img, k):
    if img is None: return []
    h, _ = enc_pil([img]); q = h[0] / np.linalg.norm(h[0])
    s = H @ q; top = np.argsort(-s)[:int(k)]
    return [(PATHS[i], f"{s[i]:.2f} | {CAPS[i]}") for i in top]

def text_to_image(text, k):
    if not text or not text.strip(): return []
    s = V @ enc_text([text])[0]; top = np.argsort(-s)[:int(k)]
    return [(PATHS[i], f"{s[i]:.2f} | {CAPS[i]}") for i in top]


# ---------------- pneumonia classifier (linear probe) + Grad-CAM ----------------
HAS_CLS = os.path.exists(CLS_PT)
if HAS_CLS:
    ck = torch.load(CLS_PT, map_location="cpu", weights_only=False)   # our own file
    head_c = nn.Sequential(nn.Dropout(0.2), nn.Linear(2048, 1))
    head_c.load_state_dict(ck["head"]); head_c = head_c.to(DEV).eval()
    MU = torch.tensor(ck["mu"], dtype=torch.float32).to(DEV)
    SD = torch.tensor(ck["sd"], dtype=torch.float32).to(DEV)
    USE_CROP = bool(ck.get("crop", False))     # the crop head needs the same crop at test time
    print("classifier loaded | centre crop:", USE_CROP)
else:
    print("classifier_head_crop.pt not found -> classifier tab will be skipped")

def jet(x):
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return np.stack([r, g, b], -1)

def classify(img):
    if img is None: return None, None
    img = img.convert("RGB")
    x = (crop80 if USE_CROP else plain)(img).unsqueeze(0).to(DEV); box = {}
    hk = model.fv.layer4.register_forward_hook(lambda m, i, o: box.update(a=o))
    with torch.enable_grad():
        h = model.fv(x); hk.remove()
        logit = head_c((h - MU) / SD).squeeze(1)
        A = box["a"]; g = torch.autograd.grad(logit.sum(), A)[0]
    cam = torch.relu((g.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True))
    cam = nnF.interpolate(cam, size=(224, 224), mode="bilinear")[0, 0]
    cam = ((cam - cam.min()) / (cam.max() - cam.min() + 1e-8)).detach().cpu().numpy()
    pr = torch.sigmoid(logit).item()
    shown = img.resize((224, 224))
    if USE_CROP: shown = shown.crop((22, 22, 202, 202)).resize((224, 224))   # same view the model saw
    base = np.array(shown) / 255.0
    over = ((0.55 * base + 0.45 * jet(cam)) * 255).astype("uint8")
    return {"NORMAL": 1 - pr, "PNEUMONIA": pr}, over

# ---------------- interface ----------------
with gr.Blocks(title="ConVIRT retrieval") as demo:
    gr.Markdown("## ConVIRT chest X-ray retrieval (research prototype, not for clinical use)\n"
                "Searches ~4k Open-I chest X-rays with a model pretrained on image-report pairs.")
    with gr.Tab("Image to image"):
        a = gr.Image(type="pil", label="Query X-ray")
        k1 = gr.Slider(1, 12, value=6, step=1, label="How many results")
        b1 = gr.Button("Search"); g1 = gr.Gallery(columns=6, height="auto")
        b1.click(image_to_image, [a, k1], g1)
    with gr.Tab("Text to image"):
        t = gr.Textbox(label="Describe a finding", value="right lower lobe consolidation")
        k2 = gr.Slider(1, 12, value=6, step=1, label="How many results")
        b2 = gr.Button("Search"); g2 = gr.Gallery(columns=6, height="auto")
        b2.click(text_to_image, [t, k2], g2)
    if HAS_CLS:
        with gr.Tab("Pneumonia classifier + Grad-CAM"):
            gr.Markdown("Linear classifier on the frozen ConVIRT image encoder, trained on the RSNA pneumonia "
                        "challenge data (frontal chest X-rays). Red areas in the heatmap raised the pneumonia score. "
                        "Student demonstration, not a medical device; the probability is for ranking, not diagnosis.")
            a3 = gr.Image(type="pil", label="Chest X-ray")
            b3 = gr.Button("Run")
            o1 = gr.Label(label="Prediction"); o2 = gr.Image(label="Grad-CAM heatmap")
            b3.click(classify, a3, [o1, o2])

demo.launch(inbrowser=True, allowed_paths=[DATA])