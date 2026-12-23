# T19/T20 Technical Validation Report

11 December 2026. Documentation and existing-evidence audit only. No training, inference, final Test-result access or Core/source modification.

## Decision summary

| Task | Recommendation / acceptance | Basis |
|---|---|---|
| T19 | **PASS recommendation** | The tracker’s Method/Setup documentation requirements are satisfied; technical departures and unresolved provenance are recorded. |
| T20 | **PASS — PI-accepted existing evidence** | The investigator accepts existing scoped execution evidence; no redundant reproduction is required. |
| T21-A / T21-B | **PENDING** | Checkpoint/data/AP-policy lock prepared; P/R reporting approval and final execution authorization remain open. |
| T22 | **PENDING** | Final handoff requires T21 artifacts and recipient acceptance. |

The original registry still lists T19/T20 as PLANNED. This report records the current acceptance basis; no original registry or tracker was changed. [EV-T19-0598](file:///<LOCAL_TASK_TRACKER>) (const phases: p4.items[2–4] = T19/T20/T21; const GUIDES: p4-3, p4-4, p4-5) [EV-T19-0597](<REPO_ROOT>/00_Governance/MASTER_RESEARCH_PROTOCOL_v1.0.2.md) (O03 lines 232–257; O09 lines 279–284; O11/O12 lines 385–409)

## T19 acceptance checklist

| Requirement | Result | Technical record |
|---|---|---|
| Architecture, identity initialization and bounded updates | VERIFIED | Dossier5–7; modules.py159–392; EV-02831 |
| All eight auxiliary terms, coefficients, reductions, masks, detach and schedules | VERIFIED | Dossier6; integration.py85–1049,1325–1365,1479–1608; EV-02830 |
| Detector freezing, buffers, gradients and EMA | VERIFIED | T05/T06 and per-run gates; Seed2026 notebook171–200,287–304 |
| Actual training settings, initialization and checkpoint selection | VERIFIED | Training_Configurations; Reproduction_Inputs; official configs and histories |
| Dataset splits, class order, corrections and explicit unknowns | VERIFIED DOCUMENTATION | T02 manifest; T15-B mapping/manifest; dossier8/22 |
| Environment/dependency/hardware scope | VERIFIED WHERE RECORDED | Environment_Portability; no universal compatibility claim |
| Inputs and reproduction instructions | VERIFIED DOCUMENTATION | Dossier22; task-specific notebook/config/source navigation |
| Deviations and unavailable provenance | DOCUMENTED | Dossier22; no invented approval log or exclusion rationale |
| Seed2026 and three-seed reconciliation | VERIFIED | Seed_Repeats, Per_Class_Results, Training_History, Numerical_Reconciliation |
| Future T21 P/R reporting decision | PENDING T21 DECISION | Precisely identified below; not a missing T19 specification |

Existing architecture and loss documentation was rechecked directly against the final source, including constants, reductions, masking, interpolation, input clamping, detach behavior and formal overrides. Core hashes match the completed run: modules.py `161bd2c344657b238e94ab5b215e51f73000eb7d4afbdac8e8639c937da307c7`; integration.py `328f6f93b7d1513a85137314fa9722c77fbd772c144e3752f15fd6f72683e0f8`. No new method specification or utility was introduced. [EV-T19-0004](<REPO_ROOT>/04_Ablation_and_Generalization/T16_Seed_Repeats/Module_Only/Runs/T16_YOLOv8m_Module_Only_S2026_R001/experiment_config.json) (artifact_manifest.json entry experiment_config.json; complete artifact)

## Seed2026 verification and final descriptive statistics

`T16_YOLOv8m_Module_Only_S2026_R001` is PASS with23/23 reported gates. Its complete406-line notebook cell and saved outputs0–2 were reviewed. All9/9 manifest entries match size/SHA-256, including the30987-byte module checkpoint. The parent file hash matches the Module config; its recorded state hash matches the accepted Head2026 report. Tensor-state/freeze facts remain official runtime evidence: checkpoints were not locally deserialized. [EV-T19-0012](<REPO_ROOT>/04_Ablation_and_Generalization/T16_Seed_Repeats/Module_Only/t16-yolov8m-module-only-s2026.ipynb) (cell[0], source lines 1–406; saved outputs[0–2], final status PASS) [EV-T19-0010](<REPO_ROOT>/04_Ablation_and_Generalization/T16_Seed_Repeats/Module_Only/Runs/T16_YOLOv8m_Module_Only_S2026_R001/artifact_manifest.json) (all nine entries) [EV-T19-0009](<REPO_ROOT>/04_Ablation_and_Generalization/T16_Seed_Repeats/Module_Only/Runs/T16_YOLOv8m_Module_Only_S2026_R001/validation_report.json) (artifact_manifest.json entry validation_report.json; complete artifact)

Training completed22 of a40-epoch cap, with best epoch12 and patience10. AdamW LR=.001;5106 trainable correction parameters and zero detector trainable parameters;14638.247s training and15343.084s total. Independent FP32 results are P=.8005655614679966, R=.7507871629283657, AP50=.829482057490881 and AP95=.5531275895589073. Selection AP95=.5531280866247651; independent minus selection is−.0000004970658578, within the1e−5 gate. Both routes remain distinct. All22 history/CSV selection scores and per-class AP means reconcile within recorded precision. [EV-T19-0008](<REPO_ROOT>/04_Ablation_and_Generalization/T16_Seed_Repeats/Module_Only/Runs/T16_YOLOv8m_Module_Only_S2026_R001/validation_metrics.json) (artifact_manifest.json entry validation_metrics.json; complete artifact) [EV-T19-0596](<REPO_ROOT>/04_Ablation_and_Generalization/T16_Seed_Repeats/Module_Only/Runs/T16_YOLOv8m_Module_Only_S2026_R001/validation_report.json) ($.official.best_val_map50_95; $.validation.mAP50-95)

All three pairs are complete. AP50/AP95 increase in each observed pair; precision/recall trade-offs vary. Mean paired AP95 improvement is **0.2644475 percentage points**, with sample SD **0.1521351 percentage points** (n=3). Exact inputs and40-digit Decimal calculations for every metric are in Seed_Repeats.csv; within-seed differences precede paired mean/SD. No significance test, bootstrap or confidence interval was introduced. Derived evidence IDs: EV-02955 and the corresponding input IDs in that table. The originally prespecified seed42 checkpoints remain the final-evaluation models.

## Investigator acceptance decision

“The principal investigator has decided to accept T20 based on existing successful execution evidence across four Kaggle accounts and the local personal computing environment.”

Source: explicit current T19 assignment,11 December2026. This is a new acceptance decision, not a historical execution artifact. Evidence ID: EV-T20-PI-ACCEPT.

## T20 rationale and portability boundary

Available successful executions support specific scopes across A/B/C/D: A—technical validation, Full and seed123; B—Head/Module/component ablations; C—YOLO11m, seed2026 and efficiency; D—loss ablations and BDD preparation. Environment_Portability.csv links exact original environment files and versions; Notebook_Review links implementation/outputs; Reproduction_Inputs maps standard inputs, configuration, parent and selection. Its historical T02R004 entry is registry metadata only because artifacts are absent; final T02R005/R006 provide the accepted dataset audit.

Recorded GPU stack: Python3.13.16, torch2.11.0+cu130, torchvision0.26.0+cu130, CUDA13.0, cuDNN92700, Ultralytics8.4.137 and oneTeslaT4. CPU manifests use Python3.13.18; the shared evaluator is pycocotools2.0.11. Account-specific mount paths are centralized and explained. [EV-T19-0610](<REPO_ROOT>/02_Validation/T03_Protocol/Runs/T03_Experiment_Protocol_S42_R001/environment.json) ($; exact dependency/version keys) [EV-T19-0623](<REPO_ROOT>/03_Main_Experiments/T09_Module_Only/Runs/T09_YOLOv8m_Module_Only_S42_R003/environment.json) ($; exact dependency/version keys) [EV-T19-0658](<REPO_ROOT>/04_Ablation_and_Generalization/T16_Seed_Repeats/Module_Only/Runs/T16_YOLOv8m_Module_Only_S2026_R001/environment.json) ($; exact dependency/version keys) [EV-T19-0635](<REPO_ROOT>/04_Ablation_and_Generalization/T12_Loss_Ablation/Runs/T12_YOLOv8m_Loss_Ablation_Structure_Off_S42_R001/environment.json) ($; exact dependency/version keys) This is scoped portability evidence, not proof that every experiment ran on every account or that other environments work.

Local content-hash/audit evidence and the PI’s personal-computer execution attestation are acknowledged. A separate archived local full-training log/environment was not identified. No Windows GPU-training or universal OS/hardware compatibility is claimed. T20 is accepted using the PI-approved existing evidence; the tracker’s new clean-environment procedure is not falsely described as newly executed. [EV-T20-PI-ACCEPT](file:///<LOCAL_MANUSCRIPT_WORKSPACE>) (Investigator acceptance decision; verbatim current task instruction dated11December2026)

The saved Seed2026 startup output supplies additional reproducibility requirements omitted from its compact environment.json: ultralytics-thop2.2.5, ultralytics-platform0.2.1 and httpx2/httpcore2 2.18.1 were installed. The runtime downloaded Arial.ttf and yolo26n.pt for the Ultralytics font/AMP check; that helper checkpoint was not the scientific detector initialization. Reproduction therefore needs the corresponding authorized network access or pre-existing runtime caches; offline execution is not established. The active Albumentations chain includes Blur, MedianBlur, ToGray and CLAHE, each with probability.01, despite zero HSV/mosaic settings. A Ray get_trial_id warning is recorded without execution failure.

A dependency-provenance discrepancy is retained: pip reports nvidia-cudnn-cu13 distribution9.19.0.56, whereas the execution's environment.json records active torch.backends.cudnn.version()=92700. Distribution metadata and an active runtime query are different observations; their library-loading relationship was not resolved without another environment inspection. Do not silently turn either into a universally validated installation recipe. This limits exact environment reconstruction, not the recorded numerical PASS gates. [EV-T19-RUNTIME-S2026](<REPO_ROOT>/04_Ablation_and_Generalization/T16_Seed_Repeats/Module_Only/t16-yolov8m-module-only-s2026.ipynb) (cell[0].outputs[0]: Successfully installed; AMP: downloading yolo26n.pt; Arial.ttf; albumentations; Requirement already satisfied: nvidia-cudnn-cu13; outputs[1]: Ray get_trial_id warning)

## T21 pre-evaluation readiness

| Model | Original checkpoint path | Verified SHA-256 | Evidence |
|---|---|---|---|
| Full | <REPO_ROOT>\03_Main_Experiments\T07_Full_Finetuning\Runs\T07_YOLOv8m_Full_Finetuning_S42_R002\best.pt | 69775f6e41b4ce3a3a6dcdc5593f3ffefc8034ffd0d17fbe689c28dabc4f3f10 | EV-T19-0664 |
| Head-Only | <REPO_ROOT>\03_Main_Experiments\T07_Head_Only\Runs\T07_YOLOv8m_Head_Only_S42_R002\best.pt | 912a3609b08494134ff8f60e18ca2c5bc0b77b9caa3539eb4a3481fd86040d4e | EV-T19-0665 |
| Module-Only | <REPO_ROOT>\03_Main_Experiments\T09_Module_Only\Runs\T09_YOLOv8m_Module_Only_S42_R003\best.pt | 7493a66f54659827bb4dbb6ccd9360d9b9bb16355c8ce73b0f99f6b6efb9eef1 | EV-T19-0666 |
| Head Continuation | <REPO_ROOT>\04_Ablation_and_Generalization\T13_Head_Continuation\Runs\T13_YOLOv8m_Head_Continuation_S42_R001\best.pt | d6868584828a3abbb62afc54d35e0ba47b5b6417ab3a5caef5101d303dd132de | EV-T19-0667 |
| Hybrid | <REPO_ROOT>\04_Ablation_and_Generalization\T14_Hybrid\Runs\T14_YOLOv8m_Hybrid_S42_R002\best.pt | 28ffa1c5b67835a9ddd90aef095a5cec51266c6c07122b0b751318560d865030 | EV-T19-0668 |

All five files exist and match their manifest size/hash. The locked roster is five seed42 YOLOv8m models for12-class ExDark Test; the original Head/Module pair also supplies matched five-class ExDark/BDD results. No YOLO11m, repeat-seed or ablation model is added post hoc. Module requires the exactHead parent plus correction state. Hybrid requires that parent plus both selected head and correction states. Exact assembly rules and paths are in T21_PreEvaluation_Lock.csv. [EV-T19-0600](<REPO_ROOT>/02_Validation/T03_Protocol/Runs/T03_Experiment_Protocol_S42_R001/experiment_matrix.csv) (task=T21-A: five seed42 rows; task=T21-B: two seed42 rows)

| Gate | State | Remaining action |
|---|---|---|
| Model roster / checkpoint bytes | VERIFIED | Recheck mounted file and tensor lineage at authorized load |
| ExDark626 Test identity | VERIFIED DOCUMENTATION | Verify mounted structural manifest; no pre-evaluation result access |
| BDD3929 night images,39359 positives,125Rider ignores,54 shared-empty images | VERIFIED MANIFEST | Match mounted images/annotations; retain all eligible images |
| Shared mapping, ignore semantics and synthetic evaluator tests | VERIFIED POLICY | Use the same ignore-aware COCOeval2.0.11 route on both domains |
| AP/NMS/FP32 settings | LOCKED POLICY |640px,batch8,FP32,retentionconf.001,class-awareNMSIoU.7,maxdet300; AP.50:.05:.95 |
| Shared P/R confidence/matching/aggregation | **PENDING PI APPROVAL** | Fix a reporting point or approve a Validation-only selection rule and lock its output before final evaluation |
| Twelve-class native max-F1 reporting | **PENDING PI CLARIFICATION** | Distinguish descriptive reporting from Test threshold selection; preserve metric definitions |
| Final execution authorization | **PENDING** | Approve the complete evaluation config/manifest before any final inference |

**Exact unresolved decision:** .001 is prediction retention, not automatically a fixed P/R point. T03 specifies maximum-mean-F1 reporting, T15-B leaves the shared fixed point open, and the master prohibits Test/target threshold selection. No approved numeric shared confidence or Validation-only selection rule was found. PI must approve the confidence, IoU/matching and aggregation definitions for shared P/R and clarify the12-class reporting rule. No arbitrary.25 default or Test/BDD-optimal threshold is inferred. AP settings can remain unchanged. Resolving this requires a reporting decision, not new training. [EV-T19-0599](<REPO_ROOT>/02_Validation/T03_Protocol/Runs/T03_Experiment_Protocol_S42_R001/experiment_protocol.md) (Training and model selection; Data and evaluation; Budget and acceptance) [EV-T19-0669](<REPO_ROOT>/04_Ablation_and_Generalization/T15_Cross_Dataset/Runs/T15_BDD100K_Night_Manifest_S42_R001/evaluation_config.json) ($.future_inference; $.evaluation; $.synthetic_test)

Shared mapping: ExDark[0,3,4,9,10]→shared[0..4]→localCOCOeval categories[1..5]. Rider is People crowd-ignore, not a positive. Positive-onlyYOLO labels are inadequate for official ignore-aware evaluation. Apply identical12-classNMS before shared remapping; preserve shared-class false positives on nonshared objects unless valid ignore applies. SharedAP uses maxDets[1,10,300], not an assumed100. [EV-T19-0670](<REPO_ROOT>/04_Ablation_and_Generalization/T15_Cross_Dataset/Runs/T15_BDD100K_Night_Manifest_S42_R001/class_mapping.json) ($.mapping; $.rider; $.other_categories; $.yolo_labels) [EV-T19-0671](<REPO_ROOT>/04_Ablation_and_Generalization/T15_Cross_Dataset/Runs/T15_BDD100K_Night_Manifest_S42_R001/target_dataset_manifest.json) ($.image_count,positive_shared_boxes,ignore_boxes,images_without_positive_shared_boxes; annotation/image_manifest/ground_truth/exdark hashes) [EV-T19-0672](<REPO_ROOT>/02_Validation/T02_Dataset_Manifest/Runs/T02_Dataset_Manifest_S42_R005/dataset_manifest.json) ($.splits; $.class_names; $.content_sha256; $.test_content_sha256; $.annotation_reconciliation)

## Remaining limitations and source protection

T19 has no outstanding substantive documentation requirement. Independent official-release byte matching, official-byte equivalence of the BDD mirror, historical exclusion rationale and Test exposure remain explicit provenance limitations. No missing local training log or optional visualization is invented. T22 awaits final evidence and recipient acceptance; prior-art acquisition limits remain unchanged and do not alter the implementation audit.

Original research file sizes/modification times were compared before/after the update; source/checkpoint hash checks passed. No original file was modified, moved, renamed or deleted. All extraction and writes remained in the authorized workspace. Original source was read as text; no Core import, training or inference was performed.
