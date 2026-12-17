# Distilled ("student") intrusion detectors: who built them, who tested them on a device (2026-11-19)

Purpose: decide whether P1 may say the SHIELD student is the first distilled IoT IDS measured on a microcontroller.
Status: NOT ADDED TO ANY PAPER (user instruction 2026-11-19). [F] full text read; [P] partial (part from a model
summary of the text); [A] abstract only; [X] not readable (paywall/login).

| Paper | Read | Student size | Hardware where latency was measured | Device = PC check |
|---|---|---|---|---|
| SHAP-pruned KD Kronecker student, arXiv 2512.19488v1 (CommNet 2025), TON_IoT | F | 3,042 params in Table II but 1,282 in text (unreconciled); 22.29 KB fp32, 22.44 KB int8 | "Google Colab environment with GPU acceleration" (Sec IV-A); MCU only claimed ("lightweight enough for microcontrollers") | no |
| DKD-KAN, arXiv 2603.03486v2, SWaT and WADI | F | 1,622 / 2,522 params; size not reported | "Kaggle environment" (Sec 4.5); no latency value | no |
| GreenShield, Sensors 2026 (PMC13030039), UNSW-NB15, CIC-IDS2017 | P | 85% fewer params than teacher; 156K params (Table 11) | Raspberry Pi 4 + fog/cloud servers, partly emulated (Mininet) and analytical; no MCU | not found |
| PLOS ONE 2026 temperature-adaptive logit-standardized KD, NSL-KDD, CIC-IDS2017 | P | about 76.5% fewer params | hardware not named; "real deployment performance still requires further validation on dedicated edge devices" (Sec 7) | no |
| Umair et al., IEEE TCE 71(4):12157, 2025 (doi 10.1109/TCE.2025.3601183), N-BaIoT, "CIC-IDS 2023" (= CICIoT2023, their ref 17), 6 merged classes | F (PDF from user, papers/refs/umair_tce2025.pdf) | CNN-LSTM student 120,747 params, 471.67 KB (Table VI); teacher 263,435 / 1.00 MB; no quantisation | Snapdragon 680 smartphone (2 GB RAM, 2.4 GHz octa-core), TFLite app: 34 ms vs teacher 48 ms per inference (Sec III-E); not an MCU | no |
| Park et al., arXiv 2609.27202 (federated TinyML, KD + pruning + quantisation) | F (2026-10-21) | 14-38 KB | "ESP32-class" in conclusion, but MCU deployment listed as future work; platform of latency not stated | no |
| DNN-KDQ, J. Cloud Computing 2025 | X (Springer login) | ? | snippet: 0.07 ms per sample, targets MCU and Raspberry Pi | ? |
| Neuro-symbolic IoT edge IDS, Springer 2026 | X | ? | snippet: 54% lower latency, edge | ? |
| Computers 2025 IoT/UAV KD IDS (doi 10.3390/computers14070291) | X (MDPI 403, no PMC) | ? | ? | ? |
| Electronics 2026 industrial control KD IDS (doi 10.3390/electronics15030644) | X (MDPI 403, no PMC) | 64.8% compression | ? | ? |
| CNN+KD on CICIoT2023 (ResearchGate) | snippet | 1,920 params | 0.198 s, scope unclear | ? |

Non-distilled IDS measured on MCUs (from MCU_DEPLOYMENT_LITERATURE.md): NAS tinyML Cortex-M4 2.48 ms; ESP32 3.2 ms;
STM32F746 8.24 ms; ESP32-C3 / Arduino Mega (De Bernardis); none checks device = PC.

SHIELD student: int8, 2,978-14,690 params, 3.7-16.4 KB; nRF52832 (64 MHz Cortex-M4F), cycle counter, median of
5 x 1,000 flows: 0.41-1.71 ms per flow; 0/1,000 predictions differ from the PC; threshold and KS identical.

Findings:
- Distilled IDS students are common (>= 11 found). Of the 6 read fully or partly, NONE measured latency on a named
  microcontroller: GPU (Colab), Kaggle, Raspberry Pi 4, unnamed hardware, or MCU as future work. None compares device
  predictions with the PC model.
- Size: our 3.7-16.4 KB is of the same order as the smallest published student (arXiv 2512.19488: 22 KB) and much
  smaller than the IEEE TCE student (472 KB). CORRECTION to the chat answer earlier today: "25 to 100 times smaller
  than published students" was too strong; it holds only against the 472 KB student.
- Allowed wording (if added later): "Among the distilled IoT intrusion detectors we found, none reports a latency
  measured on a microcontroller or checks that the device reproduces the PC decisions." Not allowed: "first ever"
  (5 papers unread, 2 behind paywalls) or "smallest".
- To close before any claim: full texts of DNN-KDQ (Springer), Computers 2025, Electronics 2026,
  neuro-symbolic Springer 2026 (IEEE TCE 2025 now read) (library access or user PDFs).

## Umair et al. (IEEE TCE 2025), full-text notes (2026-11-19)
- Protocol: Algorithm 1 cleans outliers (IQR), undersamples and standardises BEFORE the train/test split; balanced
  test sets (17,183 per class on CICIoT2023); 5-fold CV; one run reported per model (no seed spread).
- KD vs same-size model trained without KD (Table VII): accuracy 99.87% vs 98.95% (N-BaIoT), 98.71% vs 97.98%
  (CICIoT2023). This contrasts with our finding (KD vs scratch MLP not significant over seeds, p = 0.35 / 0.55 /
  0.068); their comparison is a single run on balanced, pre-processed data.
- Internal inconsistency: Sec III-D says the student "attains 99.88% and 99.87% accuracy on the N-BaIoT and CIC-IDS
  2023 datasets", but Tables II/IV and Table VIII give 99.87% (N-BaIoT) and 98.71% (CICIoT2023).
- No false-alarm-rate budget, no threshold, no distribution shift, no device-vs-PC check.
- Speed context (not directly comparable: different model type and device): their student 34 ms per inference on a
  2.4 GHz smartphone; ours 0.41-1.71 ms on a 64 MHz nRF52832 microcontroller, with 3.7-16.4 KB vs 471.67 KB.
- Conclusion for the "first measured on an MCU" question: this paper is a phone, not a microcontroller. Count now:
  7 distilled IDS papers read fully or partly, none on a named MCU, none with a device = PC check. Still unread: 4.

## Three more full texts (PDFs from the user, 2026-11-19)
| Paper | Student size | Where latency was measured | Device = PC | Notes |
|---|---|---|---|---|
| Wisanwanichthan & Thammawichai, Computers 14:291, 2025 (NSL-KDD, UNSW-NB15, CIC-IDS2017, IoTID20, UAV IDS) | (32,16) MLP, 9,521-20,816 params; no quantisation | workstation i9-9900 + RTX 2070 Super (Sec 4); about 0.024-0.029 ms per row | no | Single seed 42. Their own Table 13 CIs: KD gain over the same student without KD is significant ONLY on IoTID20; on NSL-KDD, UNSW, CIC-IDS2017 teacher/student CIs overlap. KD student is sometimes SLOWER than the non-KD student (IoTID20 2.462 vs 2.386; CIC 2.398 vs 2.382 x1e-5 s); "7-11% faster" is vs the teacher. Text/table mismatch on CIC-IDS2017 non-KD accuracy (97.88 text vs 97.81 Table 10). No FPR budget, no shift. |
| Badhan, Discover Sensors 2:15, 2026 (Edge-IIoTset) | distilled student 91.5 MB (teacher 145.2 MB), Table 5 | hardware not named; 14.8 ms vs 32.5 ms; Sec 7: "the primary limitation lies in the absence of hardware-level validation" | no | Dataset description (205,500 flows, 5 classes) does not match the public Edge-IIoTset splits; do not cite numbers without checking. |
| Umar et al., J. Cloud Computing 14:32, 2025 (DNN-KDQ, CICIDS2017 subset) | KD + int8 PTQ, 20.18 KB | workstation i9-11900K + RTX 3090 (Keras step times); Raspberry Pi 4 named for edge testing but no Pi number reported; 0.19 ms test, 0.07 ms on a 5-sample "real-time" run | no | Internal inconsistencies: accuracy 99.43% in text/Table 7 but 0.90 in Table 10 and 0.88-0.92 per class in Tables 8-9 / Fig. 20, while Fig. 16 is near perfect; 0.19 vs 0.07 ms both called the inference time. Balanced small test (<= 400 per class). Claims microcontroller suitability without a test. |

Updated count: 10 distilled IDS papers read fully or partly; none measured on a named microcontroller; none checks
device = PC. Still unread: Electronics 2026 industrial-control KD IDS (doi 10.3390/electronics15030644).
Supporting evidence for our "KD vs plain small MLP not significant" finding: Wisanwanichthan et al.'s own CIs show
a significant KD gain on only 1 of 5 datasets.

## Zhang et al., Electronics 15:644, 2026 (LightEMA-VSSM, industrial control) [F, PDF from user]
- Student 1,081,997 params, 4.16 MB (teacher 3,052,334 / 11.82 MB); FP16 inference "on edge GPUs"; inference time
  reported only as a total over the test set (84.41 s vs 120.92 s, Table 5); hardware and test-set size not stated;
  "deployed on resource-constrained embedded devices" (Sec 4.1) but no device named. No device = PC check.
- Single proprietary PLC dataset (CTGAN-augmented, 12x12 images); overall FPR 0.0155, no FPR target, no shift test.
- Inconsistencies: teacher called "EMA-enhanced VMRNN" in Sec 4.1 vs EMA-VSSM elsewhere; "36 milliseconds to 60 h"
  vs a 3.6 s device window; Table 1 is a qualitative self-rating ("Superior", "Advanced").
FINAL COUNT: 11 distilled IDS papers read in full or in part. NONE measures latency on a named microcontroller;
NONE checks device = PC; NONE tests a false-alarm budget under shift. Smallest student: Umar et al. 20.18 KB int8
(timed on a workstation); ours 3.7-16.4 KB int8, timed on an nRF52832.

## Has anyone done exactly SHIELD? (search 2026-11-21, snippet level unless marked)
SHIELD = SHAP-selected features + distillation (with attribution alignment) + int8 student + nRF52832, exact vs PC.
- SHAP-guided feature pruning + KD student + optional int8: arXiv 2512.19488 / IEEE Xplore 11288887 [F earlier]
  -> SAME CORE IDEA as SHIELD's detection part; no MCU (Colab GPU), no device = PC check.
- SHAP/XAI feature selection + KD student: ResearchGate 396704684 "Lightweight Method for IDS Leveraging Feature
  Selection and KD" [snippet]; federated SHAP-based KD for IoT botnets, Complex Intell. Syst. (s40747-025-02001-9)
  [snippet].
- Attribution-aligned distillation into an 8-bit student: X-GATE, Electronics 15:2284, 2026 (doi
  10.3390/electronics15112284) [snippet; SHAP and MCU not confirmed].
- SHAP + per-channel INT8 IDS on Raspberry Pi 4, MCU as future work: ExLightNet, Sensors 26:7023, 2026 [snippet].
=> The SHIELD METHOD is not new (SHAP-guided KD student exists). Not found anywhere: verified on a microcontroller with
exact device = PC decisions; int8-conversion robustness analysis; detector escalation setting controller capacity.
Full texts of X-GATE, ExLightNet, the federated paper and the ResearchGate paper still to read.

## Full-text pass 2026-11-21
- ExLightNet, Sensors 26:7023, 2026 [F via Europe PMC PMC13766459; Sec 5.5-5.9 summary only]: RT-IoT2022, random
  flow-level split; MI feature selection (SHAP only for explanations, DeepExplainer); KD tried and "did not improve over
  direct training" (12-class macro-F1 0.8435 vs 0.8621); weight-only per-channel INT8 (float compute path), no tool
  named, macro-F1 loss 0-0.007; latency on Raspberry Pi 4 (INT8 1.82 ms mean) and AMD EPYC; Cortex-M is future work;
  no device = PC check; fixed 0.5 threshold, FPR 2.88%; no shift test ("likely optimistic").
- LiteShield, arXiv 2605.02987 [F]: UNSW-NB15, MI + RFECV (20 features), classical ML only; no KD, no quantization, no
  hardware ("not validated on physical IoT hardware").
- Not readable (login/paywall, no PMC): X-GATE (Electronics 15:2284, MDPI, no PMC record); federated SHAP-KD
  (Complex Intell. Syst., doi 10.1007/s40747-025-02001-9); CP-LSKD (Cluster Comput., doi 10.1007/s10586-025-05597-2);
  FS+KD chapter (INISCOM 2025, LNICST, doi 10.1007/978-3-032-02362-9_21). User PDFs needed.

## Three PDFs from the user, read in full (2026-11-21); saved in D:\shield_run\papers\refs\
- yang_cplskd_clustercomput2025.pdf (CP-LSKD, Cluster Comput. 28:955): contrastive PCA (not SHAP), ladder-structured
  KD, 1,162-1,250 param student, 20-40 KB; NSL-KDD and TON_IoT; RTX 3070 PC only; Sec 4.6: "has not been deployed and
  tested on real IOT platforms"; no device = PC; no FPR budget/shift; accuracy 99.2-99.8%.
- hossain_fedshapkd_cis2025.pdf (Complex Intell. Syst. 11:422): "SHAP-based KD" = federated SHAP feature-importance
  aggregation + Random Forest (10 trees); NOT teacher-student distillation; Google Colab; 99.99% accuracy; no device.
- le_xgate_electronics2026.pdf (X-GATE, Electronics 15:2284): attribution-aligned KD (soft-rank Spearman on
  Input x Gradient, not SHAP) + attribution-masked FGSM training; 0.617M-param TinySecurityBERT, PyTorch dynamic INT8;
  latency on AMD Ryzen CPU (1.25 ms); Edge-IIoTset, stratified random split + SMOTE; Random Forest beats it on clean F1
  (97.0 vs 89.3); "rather than claiming hardware-specific microcontroller deployment" (Sec 4.4); no device = PC.
  CLOSEST to SHIELD's attribution-alignment loss: must be cited if P3 mentions that loss.
FINAL: 14 distilled-IDS papers read; none on a named MCU; none with device = PC; none with an FPR budget under shift.

## Whole SHIELD (SHAP-KD student + controller placement with capacity from the student) in one paper?
Searches 2026-11-21: none found. Closest: STFOA-CPP (CMC 2023, sea-turtle placement + blockchain IDS, no KD, capacity
not from detector); Sapkota 2025 and Sebopelo 2024 (clustering placement + separate IDS, already in P2 Table I);
Seyedkolaei 2026 (security-controller placement, no KD). No paper derives controller capacity from a distilled
detector's throughput/escalation. Status: search-level evidence, not exhaustive.
