# Presentation Script — MC Segmentation: 14-Model Benchmark

**Deck:** `MC Segmentation — 14-Model Benchmark` ([Canva Design `DAHcIR2rVzA`](https://www.canva.com/design/DAHcIR2rVzA/V_bXKEX_8slPbYAd8WYV4w/edit))  
**Team:** Group 11 — Alex Pham, Hoang Ngo, Sai Chaithrik, Mekhala, Akshay Parvthareddy  
**Advisor:** Dr. Jun Bai  
**Target Duration:** ~12–14 minutes (~1,800 spoken words at ~135 words/min) + Q&A

---

## Suggested 5-Speaker Split (Group 11)

| Speaker | Assigned Slides | Focus | Est. Time |
|---|---|---|---:|
| **Speaker 1** | Slides 1–3 (Cover, `01`, `02`) | Title, Abstract, Background & Motivation | ~2:15 |
| **Speaker 2** | Slides 4–6 (`03`, `04`, `05`) | Benchmark Protocol, 14 Models (5 Classes), Training & Metrics | ~3:00 |
| **Speaker 3** | Slides 7–9 (`06`, `07`, `08`) | Qualitative Comparison, CSAW-S & INbreast293 Pixel Results | ~3:00 |
| **Speaker 4** | Slides 10–11 (`09`, `10`) | Detection, Coverage, Point Matching & FROC Curves | ~2:30 |
| **Speaker 5** | Slides 12–15 (`11`, `12`, `13`, `14`) | Discussion, Limitations, Conclusions & References | ~2:45 |

*(If one presenter delivers the entire deck, simply ignore the handoff cues and use the built-in transitions.)*

---

## Slide-by-Slide Spoken Script

### Slide 1 — Cover (`Mammographic Microcalcification Segmentation Benchmarking`)
**Time:** ~0:25 | **Cue:** Stand confidently; greet the audience and introduce the team.

> Good morning everyone. We are Group 11 — Alex Pham, Hoang Ngo, Sai Chaithrik, Mekhala, and Akshay Parvthareddy — advised by Dr. Jun Bai.  
> Today, we present our project on **benchmarking automated segmentation models for mammographic microcalcifications** at full native resolution across whole screening mammograms.

---

### Slide 2 (`01`) — Abstract
**Time:** ~0:55 | **Cue:** Gesture briefly to the 4 bullet points as a roadmap before diving into details.

> Let me start with the big picture. Automatically segmenting microcalcifications is unusually hard because individual lesions can be as small as **1 to 20 pixels** inside massive, gigapixel-scale mammograms — and any practical system has to find them without flooding radiologists with false alarms across the rest of the breast.
>
> To evaluate this fairly, we built the **first systematic native-resolution benchmark** comparing **14 automated models across 5 architectural families**, using five patient-grouped folds on **CSAW-S** and zero-tuning external testing on **293 INbreast mammograms**.
>
> Two headline takeaways stand out right away. First, dense self-supervised foundation models with spatial adapters dominate: **Dino U-Net-L** leads in-domain CSAW-S Mean IoU at **47.4%** and strict low-false-positive FROC, while the **11.6 times smaller Dino U-Net-S** actually wins external INbreast293 Mean IoU at **39.6%**.  
> Second — and equally important — model rankings **invert** depending on whether you look at Mean IoU, Pooled IoU, Component Recall, or FROC false-positive budgets. That proves our central message: **a single Dice score is not enough** to choose a clinical microcalcification model.

---

### Slide 3 (`02`) — Background & Motivation
**Time:** ~0:55 | **Cue:** Point to the mammogram figure on the right when describing extreme scale and bright distractors.

> Why does this problem matter clinically? Microcalcifications are tiny calcium deposits whose shape and clustering are among the earliest radiological signs of ductal carcinoma in situ and invasive breast cancer.
>
> What makes them brutal for computer vision is **extreme scale imbalance**. On CSAW-S, microcalcifications occupy just **0.00334%** of all image pixels. The median lesion is only **21 pixels** wide, and nearly a quarter of all targets — **431 out of 1,785** — are **1 to 10 pixels**.
>
> Because of that, standard segmentation shortcuts fail in two ways. First, **downsampling** whole mammograms literally erases 1-to-5-pixel calcifications before the network ever sees them. Second, evaluating only on cropped positive patches hides whole-breast false alarms triggered by calcified blood vessels, surgical clips, and dense fibroglandular tissue.
>
> Prior papers use incompatible splits, different crop protocols, and isolated Dice numbers — so you cannot tell which architecture genuinely works best. That motivated our unified, native-resolution whole-mammogram benchmark.
>
> *(Optional handoff: "Next, [Speaker 2] will walk through our data protocol, the 14 models, and our evaluation design.")*

---

### Slide 4 (`03`) — Benchmark Protocol & Data
**Time:** ~1:00 | **Cue:** Emphasize "zero patient leakage" and "zero external tuning."

> To make comparisons genuinely apples-to-apples, we locked down every step of the data and inference pipeline.
>
> For development, we use **CSAW-S**: **237 mammograms** — 131 positive and 106 completely lesion-free — organized into **115 patient groups**, after excluding 15 expert-linked non-expert images. We use strict **5-fold patient-grouped cross-validation** — 92 training patient groups and 23 validation groups per fold — so images from the same patient never cross between train and validation.
>
> For external generalization, we evaluate every fold's locked checkpoint with **zero external tuning** on **INbreast293**: 293 eligible positive mammograms containing **2,678 polygon contours** and **4,043 single-pixel point annotations**.
>
> Twelve of our fourteen models share an identical native-resolution pipeline: per-image **0.1 to 99.99 percentile** 16-bit scaling, native **256-by-256** tiles — or **224-by-224** for Swin-Unet to preserve its window geometry — patient-balanced sampling biased 65% toward microcalcifications, 20% toward bright confounders, and 15% toward general tissue, plus 90-degree geometric and photometric augmentations.  
> At test time, every model runs full-image sliding-window inference with 50% overlap blending and a shared post-hoc breast tissue mask so background borders never distort scores.

---

### Slide 5 (`04`) — 14 Models Across 5 Classes
**Time:** ~1:05 | **Cue:** Gesture down the left column (Classes 1–3), then the right column (Classes 4–5).

> Instead of testing random architectures, we chose **14 models across 5 deliberate architectural classes** to answer specific scientific questions.
>
> - **Class 1: From-scratch biomedical CNNs** — **Plain U-Net**, **nnU-Net v2 2D**, and **FR-UNet**, which maintains full spatial resolution across branches specifically for thin, tiny structures.
> - **Class 2: Controlled pretraining-domain CNNs** — **EfficientNet-B5** pretrained on ImageNet versus **Mammo-CLIP-B5**, which uses the exact same encoder architecture pretrained via mammography image–text contrastive learning. This isolates whether domain pretraining helps 1-to-5-pixel localization.
> - **Class 3: Hierarchical and pure transformers** — **Swin-T** with a frozen encoder and shared convolutional decoder, contrasted against **Swin-Unet**, a fully fine-tuned pure-transformer U-Net.
> - **Class 4: Vision foundation models** — frozen **DINOv3-S** and **DINOv3-L** with our shared decoder, prompt-free **MedSAM ViT-B**, and **Dino U-Net-S** and **Dino U-Net-L**, which pair frozen DINOv3 encoders with a spatial adapter and fidelity-aware projection decoder. Comparing the 27.8-million-parameter Small model against the 323.1-million-parameter Large model directly separates adapter design from raw backbone scale.
> - **Class 5: MC-specific specialist pipelines** — **DeepMiCa** and **HDoGReg**, retrained on the exact same five patient splits to anchor general architectures against dedicated microcalcification methods.

---

### Slide 6 (`05`) — Training & Evaluation Metrics
**Time:** ~0:55 | **Cue:** Point to the top block for controlled training, then the bottom block for multi-metric scoring.

> For training, all 12 shared-protocol models use the exact same recipe: **BCE plus soft Dice loss**, **300 epochs** at 96 steps per epoch, effective batch size 16, **AdamW** with cosine decay from `3×10⁻⁴` down to `3×10⁻⁵`, and a fixed seed of 420.  
> Every 10 epochs, we evaluate full validation mammograms across **21 probability thresholds** from 0.05 to 0.99 and lock the checkpoint and cutoff that maximize CSAW-S Mean IoU. DeepMiCa and HDoGReg follow their published specialist training recipes on the exact same splits.
>
> Crucially, instead of stopping at one pixel Dice score, we evaluate four complementary dimensions on whole mammograms:
> 1. **Pixel overlap** — both image-mean and pooled IoU, Dice, Precision, Recall, plus **Contour-Only IoU** on INbreast;
> 2. **Component detection and coverage** — 8-connected Touch (`≥1 px`), stricter `25%`, `50%`, and `75%` coverage, false positives and false negatives per image, and Object IoU;
> 3. **Point-matching rules** on INbreast (`1×1`, `3×3`, `5×5`, and `Centroid ≤5 px`); and
> 4. **Free-response FROC curves** sweeping thresholds from **0.25 to 32 false positives per image**.
>
> *(Optional handoff: "Now [Speaker 3] will show you what these 14 models actually produce visually and at the pixel level.")*

---

### Slide 7 (`06`) — Qualitative Segmentation (INbreast293)
**Time:** ~0:55 | **Cue:** Point across the top header (`Original`, `Ground truth`, then the 14 models) and trace rows 1–3 (successes) vs. rows 4–6 (failures).

> Before looking at tables, let's see what the predictions actually look like on real external INbreast293 crops from Fold 1. Each column from left to right shows the **Original** 80-by-80 native crop, the **Ground truth** in orange, and all **14 models** in cyan.
>
> The top three rows show representative **success cases** across three target sizes: a large contour, a small contour, and a 1-pixel point calcification. Almost every modern encoder localizes the clear bright calcification in Row 1, though notice how **HDoGReg** misses even some clean shapes when its candidate proposal filters them out.
>
> The bottom three rows reveal where models break. In Row 4, a large low-contrast calcification is missed completely by several models — including Plain U-Net, DINOv3-S, MedSAM, EfficientNet-B5, and Mammo-CLIP — while **Dino U-Net-L**, **Swin-Unet**, **FR-UNet**, and **DeepMiCa** still recover it cleanly.  
> And in Rows 5 and 6 — small low-contrast calcifications and subtle 1-pixel specks embedded in dense parenchyma — almost every model misses or only partially detects them. That visual failure mode explains the numbers we are about to see.

---

### Slide 8 (`07`) — Pixel-Level Results: CSAW-S (14 Models)
**Time:** ~1:00 | **Cue:** Point to the top 4 rows (DINO family), then highlight `Dino U-Net-L`'s blue cells and `Swin-T`'s `71.8%` Component Recall.

> Turning to five-fold quantitative results on **CSAW-S**, all 14 models are sorted by descending **Mean IoU**, with the best score in each column highlighted in blue.
>
> The first thing that jumps out is that the **top four positions belong exclusively to DINOv3 and Dino U-Net models**.  
> **Dino U-Net-L** ranks #1 across almost every overlap and precision column: **47.4% Mean IoU**, **61.5% Mean Dice**, **43.9% Precision**, **44.1% Pooled IoU**, and the lowest false-alarm rate at just **2.96 false positives per image**.
>
> Right behind it is compact **Dino U-Net-S** at **46.0% Mean IoU** — only **1.4 points** behind the Large model despite having **11.6 times fewer parameters**, and it actually achieves the highest pixel **Recall** at **65.7%**.
>
> Meanwhile, notice two early signs of ranking flips: **Swin-T** sits fifth in Mean IoU at **43.1%**, yet it achieves the **highest Component Recall** of all 14 models at **71.8%**.  
> And at the bottom, **Mammo-CLIP-B5** trails ImageNet **EfficientNet-B5** by **6.7 IoU points**, while **DeepMiCa** collapses to **9.5% Mean IoU** and **27.9 false positives per image** because its patch-trained segmentation stage generates heavy background false alarms across CSAW-S's 106 lesion-free mammograms.

---

### Slide 9 (`08`) — External Pixel Results: INbreast293
**Time:** ~1:05 | **Cue:** Point to the top 2 rows flipping (`Dino U-Net-S` #1 Mean IoU vs. `Dino U-Net-L` #1 Pooled IoU & FP/image), and the `Contour IoU` column (~12 pts higher).

> Now look at what happens when we evaluate the exact same locked checkpoints on **INbreast293** with **zero external tuning**.
>
> Once again, the DINO family sweeps the top four spots — **but #1 and #2 flip**.  
> Compact **Dino U-Net-S** takes **#1 in Mean IoU (39.6%)**, **Mean Dice (49.4%)**, and **Contour-Only IoU (51.9%)**, slightly ahead of **Dino U-Net-L** at **39.1% Mean IoU**. Yet **Dino U-Net-L** still leads **Pooled IoU (32.8%)**, **Pooled Dice (49.2%)**, and lowest false alarms (**2.16 FP/image**). That split happens because Dino U-Net-S generalizes slightly better across diverse individual cases, whereas Dino U-Net-L is cleaner on large calcifications and background suppression.
>
> Also notice the **Contour IoU** column: excluding INbreast's single-pixel point labels jumps IoU by roughly **12 percentage points** across every model — for example, **51.9% versus 39.6%** for Dino U-Net-S. That shows how strongly single-pixel annotations depress naive pixel overlap.  
> Finally, **FR-UNet** jumps from eleventh on CSAW-S up to **sixth on INbreast** — tying Dino U-Net-S in Pooled IoU at **31.0%** and tying **nnU-Net v2 2D** for highest pixel Recall at **56.1%**.
>
> *(Optional handoff: "Next, [Speaker 4] will unpack lesion-level detection, point matching, and the FROC curves.")*

---

### Slide 10 (`09`) — Detection, Coverage & Point Matching
**Time:** ~1:15 | **Cue:** Point sequentially to the 4 blue winner columns: `Swin-T`, `Dino U-Net-S`, `nnU-Net v2 2D`, and `FR-UNet`.

> Pixel overlap only tells part of the story — in breast screening, radiologists care whether each lesion is actually detected, how completely it is covered, and how many lesions are missed.
>
> Look across the highlighted blue winners in this table — **four completely different models win different detection criteria**:
> - On CSAW-S, **Swin-T** leads Touch recall (**71.8%**) and lowest missed lesions (**2.20 FN/image**).
> - Yet when we demand stricter lesion coverage of **≥50%** and **≥75%**, **Dino U-Net-S** wins both at **55.3%** and **38.9%**.
> - On external INbreast293, **FR-UNet** — only sixth in Mean IoU — wins **Object IoU** by a wide margin at **47.7%**, because its full-resolution branches preserve tight lesion boundaries.
> - And for **INbreast single-pixel point labels**, **nnU-Net v2 2D** wins lowest missed lesions (**13.09 FN/image**) and highest point recall across **3×3 (27.4%)**, **5×5 (27.9%)**, and **Centroid ≤5 px (27.9%)**.
>
> Look at the footnote at the bottom — this is a critical methodological finding about INbreast. **60.2%** of INbreast references (**4,043 out of 6,721**) are 1-pixel point dots. When we relax matching from `3×3` to `5×5` to `Centroid ≤5 px`, recall changes by **less than 0.6 percentage points** across every model. That proves the ~13 to 15 missed lesions per image are **true misses of faint tiny specks**, not minor 1-to-2-pixel boundary shifts.

---

### Slide 11 (`10`) — FROC Curves: Rankings Invert Across FP Budgets
**Time:** ~1:15 | **Cue:** Trace the top curves from left (tight FP budget ≤2) to right (broad FP budget ≤8–16) on both CSAW-S (left) and INbreast293 (right), then point to the bottom navy summary bar.

> Locking a single threshold still mixes sensitivity with wildly different false-alarm rates — for instance, Dino U-Net-L fires **2.96 FP/image** on CSAW-S while Swin-Unet fires **16.65**. To compare models fairly at matched clinical workload, we sweep every model's probability threshold to produce **five-fold FROC curves** on CSAW-S on the left and INbreast293 on the right.
>
> As you scan from left to right across the horizontal false-positive axis, the curves **literally cross**, producing **four different winners across budgets**:
> - At **strict clinical budgets (≤2 FP/image)**, **Dino U-Net-L** clearly dominates both datasets — **54.5%** recall on CSAW-S and **37.3%** on INbreast293, widening its lead over every CNN and transformer.
> - At **moderate budgets (≤8 FP/image)**, **DINOv3-L** overtakes Dino U-Net-L on CSAW-S at **79.8%**, while compact **Dino U-Net-S** takes the lead on INbreast293 at **54.1%**.
> - And at **high-sensitivity screening budgets (≤16 FP/image)**, **Swin-T** rises to **#1 on INbreast293** at **55.7%**, closely followed by nnU-Net v2 2D and DINOv3-S.
>
> Notice also how high-FP models like Swin-Unet and FR-UNet sit far lower at tight budgets even though their locked recall looked respectable. FROC exposes those operating-point trade-offs immediately.
>
> *(Optional handoff: "Finally, [Speaker 5] will synthesize our key findings, discuss our limitations honestly, and close with our recommendations.")*

---

### Slide 12 (`11`) — Key Findings & Discussion
**Time:** ~1:00 | **Cue:** Highlight the 4 bold lead-in phrases one by one.

> Pulling all of these experiments together, four technical insights stand out.
>
> **First, dense self-supervised foundation models paired with spatial adapters clearly lead this task.** DINOv3 and Dino U-Net occupy all four top slots on both CSAW-S and INbreast293, outperforming from-scratch CNNs, pure transformers, prompt-free MedSAM, and retrained specialists.
>
> **Second, spatial-adapter design matters more than raw backbone scale.** Moving from plain DINOv3-S to **Dino U-Net-S** adds only 6.2 million trainable adapter-decoder parameters — keeping the total model **11.6 times smaller** than Dino U-Net-L — yet it retains **97%** of CSAW-S Mean IoU and beats Dino U-Net-L on external INbreast Mean IoU, component F1, and ≤8 FP FROC.
>
> **Third, domain pretraining does not automatically translate to dense tiny-object localization.** ImageNet **EfficientNet-B5** beats **Mammo-CLIP-B5** by **6.7 and 7.8 IoU points** on the exact same architecture, because global image–text contrastive training favors whole-image semantics at the expense of 1-to-5-pixel spatial acuity.
>
> **Fourth, a single Dice score actively misleads model selection.** Whether you inspect Mean Dice versus Pooled IoU, locked recall versus Object IoU, or tight versus broad FROC budgets, the winning model changes every single time.

---

### Slide 13 (`12`) — Limitations
**Time:** ~0:55 | **Cue:** Be direct and transparent — reviewers and advisors value candid limitations.

> We also want to be completely transparent about what this benchmark **does not** yet cover.
>
> First, due to compute and semester timeline constraints, this is **not yet a complete state-of-the-art ceiling** across every emerging medical architecture:
> - We evaluated prompt-free **MedSAM ViT-B (v1)**, but **MedSAM2** has not yet been benchmarked.
> - To keep our 12-model protocol strictly controlled, **nnU-Net v2 2D** was constrained to our shared 300-epoch Dice–BCE recipe — without its native automatic fingerprint planner, 1,000-epoch schedule, deep supervision, or `ResEncUNet-M` configuration. Its numbers here reflect controlled architecture parity, not an unconstrained native nnU-Net upper bound.
> - And modern **state-space / Mamba architectures** such as **U-Mamba** and **VM-UNet** could not be completed within our time window.
>
> Second, on protocol and data: all models were trained with a single random seed on CSAW-S; INbreast293 was inspected during development rather than kept strictly blind; INbreast293 contains only positive mammograms — preventing direct whole-exam specificity measurement — with 60.2% single-pixel labels; and pretraining exposure cannot be audited for public foundation weights.

---

### Slide 14 (`13`) — Conclusions
**Time:** ~0:50 | **Cue:** Slow down slightly on the final takeaway line so it lands cleanly.

> To conclude: we delivered the **first systematic, patient-grouped, native-resolution whole-mammogram benchmark** for microcalcification segmentation across **14 architectures and 5 model classes**.
>
> If you ask *"Which model is best?"*, our results give a clear answer matched to clinical deployment priority:
> - Choose **Dino U-Net-L** when **strict false-alarm control and precision** matter most — #1 CSAW-S Mean IoU (**47.4%**), #1 Pooled IoU on both cohorts, lowest FP/image (**2.96 / 2.16**), and #1 FROC at **≤2–4 FP/image**.
> - Choose **Dino U-Net-S** for the best **efficiency and external generalization** — **11.6 times fewer parameters**, #1 INbreast293 Mean IoU (**39.6%**), #1 external F1 (**53.2%**), and #1 INbreast FROC at **≤8 FP/image**.
> - Choose **DINOv3-L** or **Swin-T** for **high-sensitivity broad-budget screening** — up to **79.8%** CSAW-S recall at ≤8 FP and **55.7%** INbreast recall at ≤16 FP.
>
> Above all, our benchmark proves that **multi-metric whole-image evaluation — Mean and Pooled IoU, Component Recall, FP/FN per image, and FROC — is mandatory**. A single Dice score hides the exact clinical trade-offs that matter most.

---

### Slide 15 (`14`) — References
**Time:** ~0:10 | **Cue:** Pause briefly on references and open the floor for questions.

> Here are the 16 primary literature references behind our datasets, baseline architectures, and evaluation methodology. Thank you for listening — we would be happy to take your questions!

---

## Anticipated Q&A Cheat Sheet (6 High-Probability Questions)

1. **Q: Why did Mammo-CLIP-B5 lose to ImageNet EfficientNet-B5 even though it was pretrained on mammograms?**  
   **A:** Both use the exact same frozen EfficientNet-B5 backbone and shared decoder. Mammo-CLIP is trained with global image–report contrastive alignment, which optimizes holistic breast-level semantics rather than local 1-to-5-pixel high-frequency contrast. Dense ImageNet features preserve finer local edge/dot gradients that transfer better to tiny microcalcifications (+6.7 IoU on CSAW-S, +7.8 on INbreast293).

2. **Q: Why does compact Dino U-Net-S (27.8M) beat Dino U-Net-L (323.1M) on external INbreast293?**  
   **A:** Both share the same spatial-adapter + fidelity-aware projection decoder design, which accounts for most of the gain over plain DINOv3. On a 237-image training cohort, the smaller frozen ViT-S/16 representation paired with 6.2M trainable adapter parameters generalizes slightly more evenly across unseen INbreast scanners and density profiles (39.6% vs. 39.1% Mean IoU; 54.1% vs. 52.1% FROC at ≤8 FP), while ViT-L remains stronger on Pooled IoU (32.8% vs. 31.0%) and ultra-strict FP suppression (2.16 vs. 2.45 FP/image).

3. **Q: Why did DeepMiCa score only 9.5% Mean IoU on CSAW-S?**  
   **A:** DeepMiCa's original workflow pairs a patch-level top-k cross-entropy segmenter with a downstream lesion-level classifier. When evaluated as a standalone whole-mammogram segmenter on CSAW-S — which includes **106 completely lesion-free mammograms** — it emits **27.90 FP/image**, dragging pixel Precision down to **7.1%** and Mean IoU to **9.5%**. On positive-only INbreast293, its Mean IoU recovers to **27.1%**.

4. **Q: Was it fair to restrict nnU-Net v2 2D to 300 epochs without its auto-planner?**  
   **A:** That was a deliberate experimental trade-off: to isolate *architecture* from *training tricks* across 12 models, we held loss, patch size, sampler, optimizer, and 300-epoch budget constant. We explicitly flag this in Limitations — an unconstrained native 1,000-epoch `nnU-Net v2` with deep supervision or `ResEncUNet-M` is an important next benchmark extension alongside `MedSAM2` and Mamba (`U-Mamba`, `VM-UNet`).

5. **Q: Why is INbreast293 recall around 40–55% even for top models — is that just because of 1-pixel point labels?**  
   **A:** Partly, and we quantified both effects directly. First, single-pixel point labels depress pixel Mean IoU by **~12 points** (e.g., Dino U-Net-S jumps from 39.6% to 51.9% on contours alone). Second, when we relax point matching from `3×3` to `5×5` to `Centroid ≤5 px`, recall moves by **≤0.6 percentage points** across all 14 models — proving that missed points are genuinely undetected faint 1-to-2-pixel specks rather than small coordinate shifts.

6. **Q: Why is MedSAM ViT-B weaker than DINOv3 here?**  
   **A:** MedSAM was trained as a **box-prompted** interactive segmenter for medium-to-large anatomical regions. In an automated whole-mammogram screening pipeline without bounding-box prompts, its frozen ViT-B features struggle to separate 1-to-10-pixel bright specks from vessels and dense tissue (39.3% CSAW-S IoU, 30.1% INbreast IoU, 13.79 external FP/image).
