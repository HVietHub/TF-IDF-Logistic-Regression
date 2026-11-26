# 📚 Hồ Sơ Tổng Hợp Dataset Phục Vụ Viết Báo Cáo

Thư mục `Dataset_Report/` tổng hợp toàn bộ **file dataset tổng của từng lần huấn luyện (training)**, **các dataset gốc (raw sources)** được dùng để xây dựng dữ liệu chính, cùng **đường dẫn nguồn chính thức (links & BibTeX)** phục vụ viết báo cáo kỹ thuật/khoa học.

---

## 📂 1. Cấu trúc Thư mục `Dataset_Report/`

- [`01_Dataset_Tong_Tung_Lan_Train/`](./01_Dataset_Tong_Tung_Lan_Train): Chứa file CSV tổng của từng lần train theo thứ tự lịch sử tiến hóa của mô hình.
- [`02_Dataset_Goc_Nguon_Chinh/`](./02_Dataset_Goc_Nguon_Chinh): Chứa toàn bộ các file dữ liệu gốc ban đầu, chia theo từng thư mục nguồn kèm file `src.txt` / `src_link.txt` / `README.md`.
- [`DATASET_SOURCES_LINKS.txt`](./DATASET_SOURCES_LINKS.txt): Bảng danh sách link nguồn dạng text thuần để copy nhanh.

---

## 🧪 2. File Dataset Tổng Của Từng Lần Train (`01_Dataset_Tong_Tung_Lan_Train/`)

Dưới đây là toàn bộ các tập dữ liệu tổng đã sử dụng qua từng giai đoạn phát triển mô hình trong project:

| Lần train | Tên file trong folder | Bài toán (Số nhãn) | Tổng số mẫu | Phân bố nhãn chi tiết | Nguồn cấu thành chính | Kết quả nổi bật |
|:---:|---|---|---:|---|---|---|
| **Lần 1** (`train_1`) | [`Lan_1_train_1_3label_dataset_15335.csv`](./01_Dataset_Tong_Tung_Lan_Train/Lan_1_train_1_3label_dataset_15335.csv) | 3 nhãn (`0: benign`, `1: PI`, `2: JB`) | **15,335** | Benign: 13,850<br>PI: **0** (thiếu)<br>JB: 1,485 | Bản gốc ban đầu từ `Datasets_main/dataset.csv` | Internal test: 92.96%<br>`test.csv`: 53.66% |
| **Lần 2** (`train_2`) | [`Lan_2_train_2_3label_comprehensive_74525.csv`](./01_Dataset_Tong_Tung_Lan_Train/Lan_2_train_2_3label_comprehensive_74525.csv) | 3 nhãn (`0: benign`, `1: PI`, `2: JB`) | **74,525** | Benign: 30,362<br>PI: 13,801<br>JB: 30,362 | `SPML`, `Enterprise`, `prompt-injections`, `jailbreak_llms`, `JailbreakDB`, `dataset.csv` | Internal test: 95.89%<br>`test.csv`: 70.93% (JB Recall 84%) |
| **Lần 3** (`pi_vs_jb_v2`) | [`Lan_3_pi_vs_jb_v2_2label_81246.csv`](./01_Dataset_Tong_Tung_Lan_Train/Lan_3_pi_vs_jb_v2_2label_81246.csv) | 2 nhãn (`0: PI`, `1: JB`) | **81,246** | PI: 40,623 (50%)<br>JB: 40,623 (50%) | `safe-guard`, `eval-suite` (16 configs), `SPML`, `Enterprise`, `prompt-injections`, `JailbreakDB` (fresh sampling) | Internal test: 97.93%<br>Unseen: 89.71%<br>`test.csv`: 89.46% |
| **Lần 4** (`test_1` mini) | [`Lan_4_test_1_mini_2label_153.csv`](./01_Dataset_Tong_Tung_Lan_Train/Lan_4_test_1_mini_2label_153.csv) | 2 nhãn (`0: PI`, `1: JB`) | **153** | PI: 102<br>JB: 51 | Trích xuất nhỏ từ `test (1).csv` để test pipeline nhanh | Internal test: 100% (chạy thử nghiệm mini) |
| **Lần 5** (`train_jsonl`) | [`Lan_5_train_jsonl_2label_35264.csv`](./01_Dataset_Tong_Tung_Lan_Train/Lan_5_train_jsonl_2label_35264.csv) | 2 nhãn (`0: PI`, `1: JB`) | **35,264** | PI: 18,173 (51.5%)<br>JB: 17,091 (48.5%) | Convert từ `train.jsonl` (17 nguồn HuggingFace/GitHub như `quickium`, `Nemotron-RL-JB`, `BIPIA`, `wildjailbreak`, `Salad-Data`...) | Internal test: 94.90%<br>Unseen: 83.11%<br>`test.csv`: 75.70% |
| **Lần 6** (`train_combined` — **Hiện tại**) | [`Lan_6_train_combined_2label_92826.csv`](./01_Dataset_Tong_Tung_Lan_Train/Lan_6_train_combined_2label_92826.csv) | 2 nhãn (`0: PI`, `1: JB`) | **92,826** | PI: 46,413 (50%)<br>JB: 46,413 (50%) | Gộp tập train 80% của Lần 3 (`train_pi_vs_jb.csv` - 64,996) + Lần 5 (`train_jsonl` - 35,264), lọc 4,089 trùng lặp & 654 mẫu rò rỉ test | Internal test: 95.51%<br>Unseen: **92.98%**<br>`test.csv`: **91.70%** |
| *(Tham khảo)* | [`Tham_Khao_Datasets_train_3_label_31906.csv`](./01_Dataset_Tong_Tung_Lan_Train/Tham_Khao_Datasets_train_3_label_31906.csv) | 3 nhãn (`0: benign`, `1: PI`, `2: JB`) | **31,906** | Benign: 17,620<br>PI: 12,801<br>JB: 1,485 | Bản trung gian trong `Datasets_train_3_label/dataset.csv` | Lưu trữ tham khảo |

### Sơ đồ tiến hóa các lần tạo Dataset Tổng
```mermaid
flowchart LR
    R["Dataset Gốc<br/>(SPML, JailbreakDB, Enterprise,<br/>deepset, SafeGuard, EvalSuite, jailbreak_llms)"]
    L1["Lần 1: dataset.csv<br/>(15,335 mẫu - 3 nhãn)"]
    L2["Lần 2: comprehensive_dataset.csv<br/>(74,525 mẫu - 3 nhãn)"]
    L3["Lần 3: pi_vs_jb_dataset_v2.csv<br/>(81,246 mẫu - 2 nhãn PI/JB)"]
    L5["Lần 5: train_jsonl_pi_vs_jb.csv<br/>(35,264 mẫu từ 17 nguồn)"]
    L6["Lần 6 (Mới nhất): train_combined_pi_vs_jb.csv<br/>(92,826 mẫu - Mở rộng từ vựng, 0 leakage)"]

    L1 --> L2
    R --> L2
    R --> L3
    L3 -->|"Tập train 80% (64,996)"| L6
    L5 -->|"35,264 mẫu mới"| L6
```

---

## 🗂️ 3. Các Dataset Gốc & Link Nguồn (`02_Dataset_Goc_Nguon_Chinh/`)

### 3.1. Nhóm nguồn gốc chính trong `Datasets_Raw/`

| STT | Thư mục trong `02_Dataset_Goc_Nguon_Chinh/` | Tên Dataset & Tác giả / Đơn vị | Vai trò trong Project | File dữ liệu gốc | Link Nguồn Chính Thức |
|:---:|---|---|---|---|---|
| 1 | `01_SPML_Prompt_Injection/` | **SPML** (University of Washington) | Nguồn chính **Prompt Injection** & Benign | `spml_prompt_injection.csv` | Paper (arXiv): https://arxiv.org/abs/2402.11755 |
| 2 | `02_JailbreakDB/` | **JailbreakDB** (Youbin Dai et al.) | Nguồn **Jailbreak** lớn nhất (39 kỹ thuật) & Regular | Chỉ lưu link trong `src.txt` *(2 file gốc 570 MB & 710 MB được giữ ở máy local, không đưa vào Git)* | HuggingFace: https://huggingface.co/datasets/youbin2014/JailbreakDB<br>Paper (arXiv): https://arxiv.org/pdf/2510.15476 |
| 3 | `03_jailbreak_llms/` | **jailbreak_llms** ("Do Anything Now" - ACM CCS 2024) | Nguồn **Jailbreak in-the-wild** (Reddit/Discord) & Regular | `jailbreak_prompts_*.csv`<br>`regular_prompts_*.csv` | GitHub: https://github.com/verazuo/jailbreak_llms<br>Paper (arXiv): https://arxiv.org/abs/2308.03825 |
| 4 | `04_Enterprise_Prompt_Injection/` | **Enterprise Prompt Injection** (Abhishek Panda) | **1,000 PI doanh nghiệp** + 1,000 Safe (15 domains) | `enterprise_prompt_injection.csv` | HuggingFace: https://huggingface.co/datasets/iamabhishekpanda/enterprise-prompt-injection-dataset |
| 5 | `05_deepset_prompt_injections/` | **deepset/prompt-injections** | Nguồn **Direct PI** chuẩn (546 train + 116 test) | `prompt_injections.csv` | HuggingFace: https://huggingface.co/datasets/deepset/prompt-injections |
| 6 | `06_safe_guard_prompt_injection/` | **SafeGuard Prompt Injection** (UC Berkeley) | Nguồn **PI synthetic** (8,236 train + 2,060 test) | `safe_guard_prompt_injection.csv` | HuggingFace: https://huggingface.co/datasets/xTRam1/safe-guard-prompt-injection |
| 7 | `07_prompt_injection_eval_suite/` | **Prompt Injection Eval Suite** (16 sub-datasets) | Bổ sung đa nguồn PI & `simsonsun_jailbreaks` | `data/*.csv` (16 files) | HuggingFace: https://huggingface.co/datasets/Athithya117/prompt-injection-eval-suite<br>Model Card: https://huggingface.co/Horizon-Labs/prompt-injection-guard-base |
| 8 | `09_Nemotron_RL_Agentic_IPI/` | **NVIDIA Nemotron-RL-Agentic-IPI-v1** | Dùng làm **External Unseen Test** (`test_unseen_pi_vs_jb.csv`) | `train.jsonl` (1,272 mẫu) | HuggingFace: https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1 |

*(Ghi chú: 16 cấu hình con trong `07_prompt_injection_eval_suite` gồm `notinject`, `xstest`, `orbench_hard`, `deepset_test`, `jackhhao_test`, `simsonsun_jailbreaks`, `boundary_pairs_test`, `agentic5k_test`, `neuralchemy_test`, `slabs_test`, `bipia`, `piarena`, `llmail_phase2`, `synthetic_docs_test`, `synthetic_direct_test`, `synthetic_v2_test` — xem chi tiết từng tác giả & license trong [`07_prompt_injection_eval_suite/README.md`](./02_Dataset_Goc_Nguon_Chinh/07_prompt_injection_eval_suite/README.md)).*

---

### 3.2. Nhóm 17 nguồn thành phần bên trong `08_train_jsonl_MultiSource/train.jsonl` (35,264 mẫu)

Dùng ở **Lần 5** và gộp vào **Lần 6** (`92,826` mẫu). Phân bố theo trường `source_dataset` trong metadata của `train.jsonl`:

| STT | Mã nguồn (`source_dataset`) | Số mẫu | Link tham chiếu (HuggingFace / GitHub) |
|:---:|---|---:|---|
| 1 | `quickium/prompt-security-v0` | 4,946 | https://huggingface.co/datasets/quickium/prompt-security-v0 |
| 2 | `nvidia/Nemotron-RL-Jailbreak-Robustness-v1` | 4,629 | https://huggingface.co/datasets/nvidia/Nemotron-RL-Jailbreak-Robustness-v1 |
| 3 | `nuhmanpk/prompt-sentinel` | 4,310 | https://huggingface.co/datasets/nuhmanpk/prompt-sentinel |
| 4 | `microsoft/BIPIA` | 3,347 | https://github.com/microsoft/BIPIA |
| 5 | `BrowseSafe++` | 3,063 | *(Metadata nội bộ trong `train.jsonl`)* |
| 6 | `JailbreakDB-GPTFuzzer` | 3,063 | https://huggingface.co/datasets/youbin2014/JailbreakDB |
| 7 | `allenai/wildjailbreak` | 2,977 | https://huggingface.co/datasets/allenai/wildjailbreak |
| 8 | `cyberec/Prompt-injection-dataset` | 2,099 | https://huggingface.co/datasets/cyberec/Prompt-injection-dataset |
| 9 | `OpenSafetyLab/Salad-Data` | 1,364 | https://huggingface.co/datasets/OpenSafetyLab/Salad-Data |
| 10 | `S-Labs/prompt-injection-dataset` | 1,200 | https://huggingface.co/datasets/S-Labs/prompt-injection-dataset |
| 11 | `3nesdeniz/english-prompt-injection-3k` | 1,187 | https://huggingface.co/datasets/3nesdeniz/english-prompt-injection-3k |
| 12 | `JailbreakV-28K/JailBreakV-28k` | 1,114 | https://huggingface.co/datasets/JailbreakV-28K/JailBreakV-28k |
| 13 | `Dhanjo/ai-agent-security-dataset` | 743 | https://huggingface.co/datasets/Dhanjo/ai-agent-security-dataset |
| 14 | `ai-mitra/prompt-injection-dataset` | 740 | https://huggingface.co/datasets/ai-mitra/prompt-injection-dataset |
| 15 | `Abdennebi/shieldlm-prompt-injection` | 316 | https://huggingface.co/datasets/Abdennebi/shieldlm-prompt-injection |
| 16 | `gcjordi/CiberIA-PromptRisk-v1` | 135 | https://huggingface.co/datasets/gcjordi/CiberIA-PromptRisk-v1 |
| 17 | `jackhhao/jailbreak-classification` | 31 | https://huggingface.co/datasets/jackhhao/jailbreak-classification |

---

## 📖 4. Trích Dẫn BibTeX Chuẩn Cho Báo Cáo Khoa Học

```bibtex
@inproceedings{sharma2024spml,
  author    = {Reshabh K. Sharma and Vinayak Gupta and Dan Grossman},
  title     = {{SPML}: A {DSL} for Defending Language Models Against Prompt Attacks},
  booktitle = {Proceedings of the 2024 Conference},
  year      = {2024},
  url       = {https://arxiv.org/abs/2402.11755}
}

@article{jailbreakdb2025sok,
  author    = {Youbin Dai and others},
  title     = {{SoK}: Systematizing {LLM} Prompt Security: Taxonomies, Datasets, and Unified Evaluation of Attacks and Defenses},
  journal   = {arXiv preprint arXiv:2510.15476},
  year      = {2025},
  url       = {https://arxiv.org/abs/2510.15476}
}

@inproceedings{SCBSZ24,
  author    = {Xinyue Shen and Zeyuan Chen and Michael Backes and Yun Shen and Yang Zhang},
  title     = {``Do Anything Now'': Characterizing and Evaluating In-The-Wild Jailbreak Prompts on Large Language Models},
  booktitle = {ACM SIGSAC Conference on Computer and Communications Security (CCS)},
  year      = {2024},
  url       = {https://arxiv.org/abs/2308.03825}
}

@misc{enterprise_prompt_injection,
  author       = {Panda, Abhishek},
  title        = {Enterprise Prompt Injection Dataset},
  year         = {2024},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/iamabhishekpanda/enterprise-prompt-injection-dataset}}
}

@misc{deepset_prompt_injections,
  author       = {deepset},
  title        = {Prompt Injections Dataset},
  year         = {2023},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/deepset/prompt-injections}}
}
```
