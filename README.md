<div align="center">

<img src="./logo.png" alt="Dolmen Clothes Logo" width="260" />

# 👔 Clothes Management System v2.0 — Dolmen Clothes

> **Edition Note:** This repository contains the upgraded **AI & Computer Vision Edition (v2.0)** featuring offline **YOLOv8n (ONNX)** counter checkout, **OpenCLIP** auto-tagging, **Top-5 CBIR** visual search, and fabric defect QA. For the original lightweight desktop edition matching the initial FYP proposal, visit **[FYP_CMS_V.1.0](https://github.com/madnanch/FYP_CMS_V.1.0)**.

**An offline, production-grade desktop Inventory, POS, Profit Analytics & Computer Vision suite for clothing retail shops.**
Built with **Python**, **Tkinter**, and **SQLite (WAL)** — upgraded with a modular **`vision/`** AI engine powered by **PyTorch**, **Ultralytics YOLOv8 (ONNX)**, **OpenCLIP ViT-B-32**, and **OpenCV**.

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%2F%20ONNX-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=for-the-badge&logoColor=black)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Live%20Webcam-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Database](https://img.shields.io/badge/Database-SQLite3%20WAL-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Tests](https://img.shields.io/badge/Tests-28%20Passing%20(Core%20%2B%20GUI%20%2B%20CV)-059669?style=for-the-badge)](#-testing)

<p>
  <a href="https://doi.org/10.5281/zenodo.25766644">
    <img src="https://img.shields.io/badge/Preprint%20DOI-10.5281%2Fzenodo.25766644-2563EB?style=for-the-badge&logo=zenodo&logoColor=white" alt="Preprint DOI 10.5281/zenodo.25766644" />
  </a>
  &nbsp;
  <a href="https://doi.org/10.5281/zenodo.25766319">
    <img src="https://img.shields.io/badge/Software%20DOI-10.5281%2Fzenodo.25766319-0F766E?style=for-the-badge&logo=zenodo&logoColor=white" alt="Software DOI 10.5281/zenodo.25766319" />
  </a>
  &nbsp;
  <a href="https://orcid.org/0009-0007-5295-5844">
    <img src="https://img.shields.io/badge/ORCID-0009--0007--5295--5844-A6CE39?style=for-the-badge&logo=orcid&logoColor=white" alt="ORCID 0009-0007-5295-5844" />
  </a>
  &nbsp;
  <a href="https://github.com/madnanch/fyp-clothes-management-ai-vision/releases">
    <img src="https://img.shields.io/badge/GitHub%20Releases-v2.0.0-1E293B?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Releases v2.0.0" />
  </a>
  &nbsp;
  <a href="./LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge" alt="MIT License" />
  </a>
</p>

<p>
  <a href="#-overview">Overview</a> •
  <a href="#-computer-vision--ai-upgrades-vision">AI &amp; Vision</a> •
  <a href="#-key-features">Features</a> •
  <a href="#%EF%B8%8F-system-architecture">Architecture</a> •
  <a href="#-database-schema">Database</a> •
  <a href="#-role-based-access-control">RBAC</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-testing">Testing</a>
</p>

</div>

---

## 🌟 Overview

**Dolmen Clothes Management System (v2.0 — Computer Vision Edition)** is a complete offline desktop application engineered for clothing retailers, combining a zero-bloat **Tkinter + SQLite** retail backbone with a modular **`vision/` Computer Vision package** (PyTorch, Ultralytics YOLOv8, OpenCV, Fashion-CLIP / ResNet50, ONNX Runtime & FAISS).

<!-- Record a 60-second GIF of AI Auto-Tagging, Visual Search & YOLOv8 Checkout and save as benchmarks/demo.gif -->
<!-- ![Dolmen Clothes CMS — Computer Vision Demo](./benchmarks/demo.gif) -->

- **Categorized Clothing Inventory + AI Auto-Tagging** — Organize apparel by target group (**Men / Women / Kids**), season (**Summer / Winter / All Season**), **Color**, and **Apparel Type**, auto-filled from a garment photo via `vision/tagger.py`.
- **Top-5 Visual Search (CBIR) in POS** — Click **Search by Image** beside the POS text bar to retrieve the Top-5 visually similar in-stock garments via cosine similarity (`vision/cbir.py` + SQLite `item_embeddings` / FAISS).
- **Barcode-Free Visual Checkout & Fabric Defect QA** — Real-time **YOLOv8** counter detection for rapid POS billing and stock-intake stain/tear inspection (`vision/detector.py` + SQLite `quality_checks`).
- **Strict Stock Integrity & Automated Profit Engine** — Stock levels change *only* through **Sales** and **Purchases**, with SQLite WAL mode, rotating logs, daily automatic backups, and calendar-powered TXT/PDF reports.

---

## 🧠 Computer Vision & AI Upgrades (`vision/`)

| Upgrade | Module & Panel | Capabilities |
| :--- | :--- | :--- |
| **1. Automated Apparel Tagging** | `vision/tagger.py` → **Inventory** | Upload or webcam-capture a garment photo to auto-fill **Category**, **Season**, **Color**, and **Apparel Type** with confidence scores (Fashion-CLIP / OpenCLIP + perceptual LAB color extraction). |
| **2. Visual Search (CBIR)** | `vision/cbir.py` → **POS** | **Search by Image** button next to the POS search bar. Extracts L2-normalized CLIP / ResNet50 embeddings stored in SQLite (`item_embeddings`) and retrieves the **Top-5 similar in-stock garments** via FAISS / cosine similarity. |
| **3. Visual Checkout & Defect QA** | `vision/detector.py` → **POS & Stock Entry** | Real-time threaded **YOLOv8** (PyTorch / ONNX CPU) webcam detection with FPS & latency overlay for barcode-free counter billing, plus fabric stain/tear quality inspection logged to `quality_checks`. |
| **4. Quantitative Benchmarks** | `benchmarks/run_benchmarks.py` | Reproducible offline evaluation suite exporting accuracy, Top-1/Top-5 CBIR recall, CPU FPS, and ms/image latency to [benchmarks/results/BENCHMARKS.md](./benchmarks/results/BENCHMARKS.md). |

## 🔄 Edition Comparison: v1.0 (Core) vs. v2.0 (AI & Computer Vision)

| Feature / Layer | [v1.0 — Core Desktop Edition](https://github.com/madnanch/FYP_CMS_V.1.0) | [v2.0 — AI & Computer Vision Edition](https://github.com/madnanch/fyp-clothes-management-ai-vision) |
| :--- | :--- | :--- |
| **Core POS, Inventory & Reports** | ✅ Complete (Tkinter, SQLite, RBAC, Light/Dark UI, TXT/PDF) | ✅ Preserved & hardened with SQLite WAL mode, audit logs & backup/restore |
| **AI & Vision Features** | *Not included (Manual entry & text search)* | **Auto-tagging** (`OpenCLIP`), **Top-5 Visual Search (CBIR)**, **YOLOv8n ONNX** counter checkout & **Fabric Defect QA** |
| **Database & Testing** | Standard SQLite3 with 24 Core/GUI tests | **SQLite WAL**, daily auto-backups, **28 automated tests** & quantitative CPU ablation benchmarks |

### 📊 Offline CPU Benchmarks & Ablation Study (`Intel Core i5-2430M CPU`)

| Module | Active Backend | Key Accuracy Metric | Avg CPU Latency | Throughput |
| :--- | :--- | :--- | :---: | :--- |
| **Apparel Auto-Tagging** | `fashion-clip` (OpenCLIP ViT-B-32) | Color Acc: **100.0%** | `417.1 ms` | Offline CPU |
| **Visual Search (CBIR)** | `fashion-clip` (512-d Cosine) | **Top-1: 100.0%** / **Top-5: 100.0%** / **MRR@5: 1.000** | `519.6 ms` | Beats ResNet50 (27.8% Top-1) |
| **Counter Detection** | `yolov8n-onnx` (ONNX Runtime 1.19) | 640×480 live frame localization | `307.2 ms` | **3.26 FPS** *(vs 3.10 FPS PyTorch)* |
| **Fabric Defect QA** | `anomaly-patch-fallback` *(or `defect-yolov8n`)* | Stain & Tear **F1: 100.0%** | `22.1 ms` | Stock Intake QA |

<p align="center">
  <img src="./benchmarks/results/cbir_ablation.png" alt="CBIR Ablation: OpenCLIP vs ResNet50 vs Spatial Descriptor" width="49%" />
  <img src="./benchmarks/results/detector_ablation.png" alt="YOLOv8n Ablation: PyTorch vs ONNX CPU" width="49%" />
</p>

### 👗 Real-Dataset Benchmark (`Fashion-MNIST` — 6 Clothing Classes, 600 Real Images)

Evaluated zero-shot with zero fine-tuning via `python benchmarks/eval_real_fashion.py` across `T-Shirt`, `Trousers`, `Sweater`, `Dress`, `Jacket`, and `Shirt` (100 real images per class):

| Evaluation Task | Model / Backend | Key Real-Image Metrics | Avg CPU Latency |
| :--- | :--- | :--- | :---: |
| **Zero-Shot Apparel Tagging (600 imgs)** | `OpenCLIP ViT-B-32` | **Accuracy: 75.5%** • **Macro-F1: 75.5%** (`Trousers 97.5%`, `Sweater 84.5%`, `Dress 75.7%`) | `419.2 ms` |
| **Real-Image CBIR (360 Gal / 240 Qry)** | `OpenCLIP ViT-B-32` (512-d) | **Top-1: 80.0%** • **Top-5 Recall: 94.6%** • **MRR@5: `0.859`** | `419.2 ms` |
| **Real-Image CBIR Baseline** | `ResNet50` (2048-d) | Top-1: `68.8%` • Top-5 Recall: `92.5%` • MRR@5: `0.783` | `289.3 ms` |
| **Real-Image CBIR Fallback** | `Spatial Descriptor` (144-d) | Top-1: `45.0%` • Top-5 Recall: `81.3%` • MRR@5: `0.592` | `0.82 ms` |

<p align="center">
  <img src="./benchmarks/results/real_fashion_eval.png" alt="Real Fashion-MNIST Zero-Shot F1 and CBIR Ablation (600 Images)" width="88%" />
</p>

<p align="center">
  <img src="./benchmarks/results/real_cbir_qualitative.png" alt="Qualitative OpenCLIP Top-5 Visual Retrieval Examples on Real Fashion-MNIST" width="84%" />
</p>

> Full tables & JSON metrics in [benchmarks/results/BENCHMARKS.md](./benchmarks/results/BENCHMARKS.md) and [benchmarks/results/real_fashion_results.json](./benchmarks/results/real_fashion_results.json). Run `pip install -r requirements.txt && python -m vision.setup_models` once while online to cache **YOLOv8n (ONNX)**, **OpenCLIP**, and **ResNet50** locally in `models/`, then reproduce anytime with `python benchmarks/run_benchmarks.py` and `python benchmarks/eval_real_fashion.py`.

---

## ✨ Key Features

| Module | Capabilities |
| :--- | :--- |
| 🏠 **Dashboard** | Live KPI cards (Total Stock, Today's Revenue, Today's Profit for Admin, Low-Stock Alerts), interactive **7-day sales chart**, and one-click low-stock jump list. |
| 🛒 **Point of Sale (POS)** | Fast search & filter chips, **🔍 Search by Image (Top-5 CBIR)**, **📷 Visual Checkout (YOLOv8)**, quick-add & quantity nudge controls, **real-time cart stock reservation**, built-in **cash & change calculator**, and instant **TXT / PDF receipt** generation. |
| 📦 **Inventory Management** | Add, edit, and **soft-delete** clothing items with **📷 Photo & AI Auto-Tag** (`Category`, `Season`, `Color`, `Apparel Type`) and automatic visual embedding indexing. Sortable columns (`▲`/`▼`), red low-stock highlighting (`≤ 5` units), price-margin warnings, and multi-attribute search. |
| 🚚 **Stock Entry (Purchases)** | Restock items with category filtering, read-only display of stored cost/sale prices & current stock, **🔍 Inspect Quality (CV)** stain/tear verification, and a live **QA** status column in the recent purchases audit log. |
| 📊 **Reports & Analytics** | **5 Time Periods** (Daily, Weekly, Monthly, Yearly, Custom) with an interactive clickable mini-calendar. **4 Report Sections**: Stock Valuation & Breakdown, Sales Summary, Purchases Summary, and Net Profit & Margin. Export to **TXT / PDF** or **Print** directly. |
| ⚙️ **Settings & Maintenance** | Centralized shop profile, password change, **💾 Backup DB**, **♻️ Restore DB** (with automatic pre-restore safety snapshot), and **🧠 Re-index CV** catalog embeddings. |
| 🔐 **Auth & User Management** | First-run **System Admin** bootstrap, admin-authorized user registration, user CRUD & password resets, **PBKDF2-SHA256** salted hashing (100,000 iterations), audit logging, and last-admin/self-deletion safeguards. |
| 🎨 **UI & Theming** | Hand-coded modern Tkinter interface with live **Light & Dark Mode** switching (preserving active screen), high-DPI Windows scaling (`SetProcessDpiAwareness`), toast notifications, and zero-overflow responsive layout (`1100×700` min). |

---

## 🏗️ System Architecture

The application follows a clean **4-layer modular architecture** separating presentation, offline Computer Vision inference, centralized SQLite business logic, and reporting/export services.

```mermaid
flowchart TB
    subgraph UI["🖥️ Presentation Layer (Tkinter / ttk)"]
        direction LR
        MAIN["main.py<br/>App Shell, Auth, RBAC Nav,<br/>Daily Backup, Logging & High-DPI"]
        PANELS["panels.py<br/>Dashboard • POS • Inventory<br/>Purchases • Reports • Users • Settings"]
        COMP["components.py<br/>ModernButton, PasswordEntry,<br/>Sortable Treeview, Filter Chips"]
        CFG["config.py & logger.py<br/>Light/Dark Themes, CV Thresholds,<br/>Rotating File Logs"]
    end

    subgraph CV["🧠 Offline Computer Vision Layer (vision/)"]
        direction LR
        PIPE["pipeline.py<br/>Async Thread-Safe Facade"]
        TAG["tagger.py<br/>OpenCLIP Auto-Tagging<br/>+ LAB Color Extraction"]
        CBIR["cbir.py<br/>OpenCLIP / ResNet50<br/>Top-5 Visual Search"]
        DET["detector.py<br/>YOLOv8n ONNX Counter<br/>+ Fabric Defect QA"]
        CAM["camera.py<br/>Threaded OpenCV Webcam<br/>+ Disk Upload Fallback"]
    end

    subgraph CORE["⚙️ Business Logic & Data Layer"]
        DB["database.py (DBManager)<br/>SQLite WAL • Auth • Atomic Sales<br/>Embeddings • Quality Checks • Audit & Backup"]
    end

    subgraph REP["📄 Reporting & Output Layer"]
        RPT["reports.py<br/>calendar Date Ranges • Report Builder<br/>TXT / PDF Export • Receipt Engine • Print"]
    end

    subgraph STORAGE["💾 Local Offline Persistence"]
        direction LR
        SQLITE[("clothes_system.db<br/>SQLite3 WAL")]
        MOD["📁 models/<br/>YOLOv8n ONNX • OpenCLIP • ResNet50"]
        IMGS["📁 item_images/<br/>Garment & QA Photos"]
        BKP["📁 backups/ & logs/<br/>Auto Snapshots & Logs"]
        OUT["📁 receipts/ & reports/<br/>TXT / PDF & Printer"]
    end

    MAIN --> PANELS
    PANELS --> COMP & PIPE & CAM
    PIPE --> TAG & CBIR & DET
    MAIN & PANELS & COMP & PIPE --> CFG
    MAIN & PANELS & PIPE --> DB
    PANELS --> RPT
    DB --> SQLITE & BKP
    PIPE --> MOD & IMGS
    RPT --> OUT
```

### 🔄 Centralized Data & Stock Integrity Flow

```mermaid
flowchart LR
    A["📦 Inventory<br/>(Enter item & prices once)"] --> B["🚚 Stock Entry<br/>(+) Adds Stock<br/>Records Cost"]
    A --> C["🛒 New Sale (POS)<br/>(−) Deducts Stock<br/>Locks Profit"]
    B --> D[("SQLite DB<br/>Single Source of Truth")]
    C --> D
    D --> E["🧾 Receipt<br/>(TXT / PDF)"]
    D --> F["📊 Reports & Dashboard<br/>(Stock • Sales • Purchases • Profit)"]
```

> **Formula enforced in `database.py`:**
> `Profit = (Stored Sale Price − Stored Purchase Price) × Quantity` — calculated and locked at transaction time so historical profit remains accurate even if prices change later.

---

## 🗄️ Database Schema

`clothes_system.db` runs in **SQLite WAL mode** with production indexes and **safe automatic schema migrations** (upgrading v1.0 databases in-place without data loss, and migrating any legacy plain-text passwords to salted PBKDF2-SHA256 hashes).

```mermaid
erDiagram
    USERS {
        int id PK
        string username UK
        string password "Salted PBKDF2-SHA256"
        string role "admin | staff"
    }

    SHOP_INFO {
        int id PK "CHECK (id = 1)"
        string name
        string address
        string phone
        string terms
    }

    ITEMS {
        int id PK
        string name
        string category "Men | Women | Kids"
        string season "Summer | Winter | All Season"
        string color "AI / Manual"
        string apparel_type "Shirt | Kurta | Jacket | ..."
        string image_path "Local garment photo"
        real purchase_price
        real sale_price
        int stock
        int active "1 = Active, 0 = Soft-Deleted"
    }

    SALES {
        int id PK
        string receipt_id
        int item_id FK
        int quantity
        real sale_price
        real cost_price
        real profit
        real total
        string date
        string sold_by
    }

    PURCHASES {
        int id PK
        int item_id FK
        int quantity
        real purchase_price
        real total_cost
        string date
        string added_by
    }

    ITEM_EMBEDDINGS {
        int id PK
        int item_id FK
        string model_name "fashion-clip | resnet50 | spatial-descriptor"
        int dim "512 | 2048 | 144"
        blob vector "L2-normalized float32"
        string image_path
        string created_at
    }

    QUALITY_CHECKS {
        int id PK
        int item_id FK
        int purchase_id
        string status "PASS | FLAGGED"
        string defects_json
        string image_path
        string checked_by
        string date
    }

    AUDIT_LOG {
        int id PK
        string username
        string action "BACKUP | RESTORE | ..."
        string entity
        string details
        string timestamp
    }

    ITEMS ||--o{ SALES : "sold in"
    ITEMS ||--o{ PURCHASES : "restocked via"
    ITEMS ||--o{ ITEM_EMBEDDINGS : "indexed by"
    ITEMS ||--o{ QUALITY_CHECKS : "inspected by"
```

---

## 🔐 Role-Based Access Control

Access is enforced on every navigation event via `PAGE_ACCESS` in `main.py`:

| Screen / Capability | 👑 Admin | 👤 Staff |
| :--- | :---: | :---: |
| **Dashboard** (Stock, Revenue, Alerts) | ✅ *(+ Profit KPI)* | ✅ *(No Profit KPI)* |
| **New Sale (POS)** & Receipts | ✅ | ✅ |
| **Inventory** (Add / Edit / Soft-Delete) | ✅ | ❌ |
| **Stock Entry** (Purchases) | ✅ | ❌ |
| **Reports** (TXT / PDF / Print) | ✅ | ❌ |
| **User Management** (Add / Reset / Delete) | ✅ | ❌ |
| **Settings** (Shop Profile & Password) | ✅ | ❌ |
| **Light / Dark Theme Toggle** | ✅ | ✅ |

---

## ✅ Proposal Requirement Mapping

| # | Proposal Requirement | Implementation in Codebase |
| :-: | :--- | :--- |
| **1** | **User Registration & Authentication** | First-run *Create Admin Account* bootstrap; *Register here* on login (admin-authorized); **Users** panel (register / reset password / delete); Login & Logout; salted `PBKDF2-SHA256` hashing (`database.py`, `main.py`). |
| **2** | **Clothing Item Management** | **Inventory** panel → Add / Edit / Soft-Delete (`active = 0` preserves historical integrity). |
| **3** | **Item Search & Filtering** | Unified search on Inventory & POS by **Name, ID, or Any attribute** + **Category**, **Season**, and **Low-Stock** filter chips. |
| **4** | **Sales Management** | **New Sale (POS)** → atomic stock deduction in a single transaction; cart-aware oversell prevention; cash/change calculator; instant receipt generation. |
| **5** | **Purchase Management** | **Stock Entry** → purchased quantity added to inventory with full cost calculation and purchase audit history. |
| **6** | **Stock Updates** | Stock quantities change **strictly** through Sales and Purchases — never directly editable on item records. |
| **7** | **Report Generation** | **Reports** panel → Daily / Weekly / Monthly / Yearly / Custom; sections for Stock, Sales, Purchases & Profit; **Save TXT / PDF** and **Print**. |
| **8** | **Calendar Handling** | `calendar.monthrange`, `calendar.weekday`, `calendar.month_name`, `calendar.day_name`, and interactive mini-calendar (`reports.py`, `panels.py`). |
| **9** | **Centralized Data Entry** | Items & shop info are entered once and reused across POS, Stock Entry, Reports, Receipts, and Dashboard (`database.py`). |
| **10** | **Automated Profit Calculation** | `Profit = (sale_price − purchase_price) × qty` locked at sale time; prices are never manually typed during sales or purchases. |
| **11** | **Standard Library / Hand-Coded UI** | Built with `tkinter`, `sqlite3`, `calendar`, `datetime`, `hashlib`, `secrets`, `os`, `ctypes` — hand-coded UI without drag-and-drop builders. |

---

## 📁 Project Structure

```text
FYP_CMS_V.2.0/
├── main.py                     # App shell, login/registration, RBAC nav, daily auto-backup, logging
├── panels.py                   # All 7 screens: Dashboard, POS (CBIR/Checkout), Inventory (Auto-Tag), Purchases (QA), Reports, Users, Settings
├── database.py                 # Hardened SQLite WAL engine, migrations, embeddings, quality_checks, audit_log, backup/restore
├── reports.py                  # Calendar-based date ranges, report builder, TXT/PDF export, receipts & printing
├── components.py               # Reusable styled widgets (ModernButton, PasswordEntry, sortable tables, filter chips)
├── config.py                   # Light/Dark palettes, typography, categories, apparel types, CV thresholds & paths
├── logger.py                   # Rotating file logger (logs/app.log) & global crash exception hook
├── requirements.txt            # Offline-friendly Core + Computer Vision dependencies
├── main.spec                   # PyInstaller build specification (with vision/ hidden imports)
├── vision/                     # Modular Offline Computer Vision Package
│   ├── __init__.py
│   ├── setup_models.py         # One-time offline weight downloader & YOLOv8n ONNX exporter
│   ├── camera.py               # Non-blocking threaded OpenCV webcam + FPS HUD + disk upload fallback
│   ├── tagger.py               # Upgrade 1: OpenCLIP attribute auto-tagger + dominant color extraction
│   ├── cbir.py                 # Upgrade 2: OpenCLIP / ResNet50 / Spatial Top-5 CBIR visual search
│   ├── detector.py             # Upgrade 3: YOLOv8n ONNX counter detection & fabric defect QA
│   └── pipeline.py             # Unified async facade connecting vision/ to Tkinter panels
├── benchmarks/                 # Upgrade 4: Quantitative CV Benchmarks & Ablation Suite
│   ├── run_benchmarks.py       # Benchmarks OpenCLIP vs ResNet50 & YOLOv8n PyTorch vs ONNX + generates plots
│   ├── eval_real_fashion.py    # Real Fashion-MNIST (600 imgs) & local shop-photo zero-shot/CBIR evaluator
│   └── results/                # BENCHMARKS.md, JSON metrics, ablation plots & qualitative Top-5 CBIR grid
├── tools/
│   └── capture_and_train.py    # Interactive live-webcam dataset collector & local YOLOv8n ONNX trainer
├── tests/
│   ├── test_core.py            # 18 unit tests: auth, inventory, sales, purchases, profit, migrations & reports
│   ├── test_gui.py             # 6 GUI tests: Light/Dark zero-overflow rendering (1100x700), widgets & RBAC
│   └── test_vision.py          # 4 CV & production DB tests: auto-tag, Top-5 CBIR, defect QA, backup/restore
├── models/                     # Local cached weights (yolov8n.onnx, OpenCLIP, ResNet50) — gitignored
├── item_images/                # Saved garment & QA inspection photos — gitignored
├── backups/                    # Automatic daily & manual SQLite snapshots — gitignored
├── logs/                       # Rotating application logs — gitignored
├── receipts/                   # Auto-generated TXT & PDF sale receipts — gitignored
└── reports/                    # Auto-generated TXT & PDF business reports — gitignored
```

---

## 🛠️ Tech Stack

| Layer | Technology | Notes |
| :--- | :--- | :--- |
| **Language** | Python `3.8+` | Core runtime |
| **Desktop GUI** | `tkinter` / `ttk` | Hand-coded modern UI with Light & Dark themes |
| **Database** | `sqlite3` (WAL Mode) | Embedded local DB (`clothes_system.db`) with migrations, indexes & online backups |
| **Computer Vision** | `PyTorch`, `Ultralytics (YOLOv8)`, `OpenCLIP`, `TorchVision (ResNet50)` | Offline zero-shot attribute tagging, Top-5 CBIR visual search & object detection |
| **Inference & Imaging** | `ONNX Runtime`, `OpenCV`, `Pillow`, `NumPy`, `FAISS` *(optional)* | CPU-accelerated inference, threaded webcam streaming & cosine similarity search |
| **Benchmarks & Plots** | `matplotlib` | Automated ablation study charts & Markdown/JSON metrics |
| **Security** | `hashlib` (`pbkdf2_hmac`), `secrets` | Salted PBKDF2-SHA256 password hashing & constant-time verification |
| **PDF & Packaging** | `fpdf`, `pyinstaller` | Printable PDF receipts/reports & standalone Windows `.exe` via `main.spec` |

---

## 🚀 Quick Start

#### Prerequisites
- **Python 3.8 or higher** (with Tkinter included — standard on Windows Python installers).

### 1. Clone & Navigate
```bash
git clone https://github.com/madnanch/fyp-clothes-management-ai-vision.git
cd fyp-clothes-management-ai-vision
```

### 2. Install Dependencies & Cache Offline CV Models *(One-Time Online Setup)*
```bash
# Optional CPU-only PyTorch wheels (smaller & faster on laptops without NVIDIA GPU)
pip install --prefer-binary torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install --prefer-binary -r requirements.txt

# Download & cache YOLOv8n (+ ONNX export), OpenCLIP ViT-B-32, and ResNet50 into models/
python -m vision.setup_models
```
> **Zero-Download Fallback Mode:** Even before installing PyTorch/Ultralytics, the app runs out of the box using lightweight offline Pillow fallbacks for auto-tagging, Top-5 visual search, counter localization, and fabric defect QA.

### 3. Launch the Application *(100% Offline)*
```bash
python main.py
```

### 4. *(Optional)* Capture Real Camera Data & Fine-Tune YOLOv8n Locally
```bash
# Interactive menu: webcam dataset capture, manual folder init, local YOLOv8n training & ONNX export
python tools/capture_and_train.py
```

> **First-Run Setup:** When launching with a fresh database, the app automatically prompts you to **create the initial System Admin account** before entering the dashboard.

---

## 🧪 Testing & Benchmarks

The project includes an automated `unittest` suite of **28 tests** covering **core business logic**, **GUI rendering / overflow checks in Light & Dark modes**, and **Computer Vision + production DB features**.

```bash
# Run the complete 28-test suite (core + GUI + vision)
python -m unittest discover tests -v

# Or run suites individually
python -m unittest tests.test_core -v
python -m unittest tests.test_gui -v
python -m unittest tests.test_vision -v

# Reproduce quantitative CV benchmarks & Matplotlib ablation charts
python benchmarks/run_benchmarks.py
```

**What is verified:**
- ✅ User registration, salted password hashing, validation, and last-admin/self-deletion guards
- ✅ Item validation, multi-attribute search (including `color` & `apparel_type`), and soft-delete history retention
- ✅ Atomic sales, oversell prevention, automatic profit calculation, and purchase stock updates
- ✅ Calendar period computation (`Daily` / `Weekly` / `Monthly` / `Yearly` / `Custom`) and report accuracy
- ✅ Zero-overflow GUI rendering across all 7 screens at `1100×700` in **both Light and Dark mode**, theme persistence, filter chips, POS change calculator, and RBAC guards
- ✅ Offline AI Auto-Tagging, Top-5 CBIR visual search, YOLOv8n-ONNX counter localization, fabric defect QA logging, `PurchasePanel` QA status join, audit logging, and online SQLite backup/restore

---

## 🏗️ Build Windows Executable

Package the application into a standalone Windows `.exe` using the included `main.spec`:

```bash
pip install pyinstaller
pyinstaller main.spec
```

The executable is generated at `dist/main.exe` with bundled UI assets and external portable folders (`models/`, `item_images/`, `backups/`, `logs/`, `receipts/`, `reports/`) kept beside the executable.

---

## 📖 Citation

If you use this software, benchmark suite, or preprint in your research, please cite:

> M. A. Saleem and Asadullah, *"Edge-Native Offline Computer Vision for Apparel Retail Operations: Zero-Shot Prompt Ensembling, Embedded SQLite Visual Retrieval, and CPU-Deterministic Real-Time Inspection,"* Dec. 29, 2026, Zenodo. **Preprint DOI:** [10.5281/zenodo.25766644](https://doi.org/10.5281/zenodo.25766644) | **Software DOI:** [10.5281/zenodo.25766319](https://doi.org/10.5281/zenodo.25766319).

---

<div align="center">

### 👨‍💻 Credits

**Developed by:** Muhammad Adnan Saleem (BC140200545) [![ORCID](https://img.shields.io/badge/ORCID-0009--0007--5295--5844-A6CE39?style=flat-square&logo=orcid&logoColor=white)](https://orcid.org/0009-0007-5295-5844) &nbsp;|&nbsp; **Supervised by:** Sir Asadullah (Virtual University of Pakistan)

<sub>Final Year Project (FYP) — Clothes Management System v2.0 (Offline Computer Vision &amp; AI Edition)</sub>

</div>
