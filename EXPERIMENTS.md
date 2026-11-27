# Experiment log

It is already at the root of your repository; fill it in as you go.

**What counts as a step.** One change to the data handling, the network, the
training or the prediction, applied on top of the previous step, with the
reason you expected it to help. Another seed, a rerun or the same change twice
is not a step. An ensemble counts once, however many models are in it.

**What counts as an improvement.** The out-of-fold RMSE of the four
`group_strict` folds (the four `*_val.csv` files pooled, `eval_ok` rows) is
lower than the step before. The leaderboard does not count here.

The signature needs at least four steps that improved, in one chain from the
reference to your selected submission. Steps that did not help stay in the
table, marked "no", and the next step builds on the last one that did.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | the reference, your own run (about 0.194) | | `configs/reference.yaml` | 0.1736 | 0.1810 | 0.2342 | 0.1816 | **0.1968** | yes |
| 1 | ImageNet-pretrained MobileNetV4-Conv-Small instead of SmallCNN, fine-tuned; backbone at 0.1 × lr, batch 16 | features learned on ImageNet should detect blur and fine detail better than a 25k-weight network trained from scratch on 1841 photographs | `configs/step1_mnv4s.yaml` | 0.1234 | 0.1269 | 0.1441 | 0.1200 | **0.1294** | yes |
| 2 | step 1 with the backbone frozen (no gradients, BatchNorm kept at the ImageNet statistics); only the head learns | the usual transfer-learning baseline: 1841 photographs are few, and a fixed feature extractor cannot overfit them; tests whether fine-tuning the backbone is what helped | `configs/step2_frozen.yaml` | 0.1809 | 0.1782 | 0.1858 | 0.1796 | **0.1815** | no |
| 3 | step 1 at 1024 px instead of 768 (the resize cache itself, no downscale); float16 so batch 16 still fits | error analysis of step 1: the worst errors are pages small in the frame (text too small at 768 px, underestimated) and sensor noise (averaged away by the downscale, overestimated) | `configs/step3_1024.yaml` | 0.1223 | 0.1302 | 0.1514 | 0.1259 | **0.1339** | no* |
| 4 | step 1 with geometric augmentation that keeps the label: shrink to 0.75–1 of the square (inside the one resize) and rotate by a random multiple of 90°, also float16, for speed only | step 1 overfits (train RMSE 0.07, validation 0.12–0.14) and underestimates pages small in the frame and some photographers across the board | `configs/step4_geomaug.yaml` | 0.1422 | 0.1291 | 0.1577 | 0.1356 | **0.1427** | no |
| 5 | step 1 with a random rotation by a multiple of 90° only (step 4 without the shrink) | step 4 was worse overall but better on landscape photographs (0.141 → 0.127), and the test set has twice their share (15.7 % against 8.4 %) | `configs/step5_rot90.yaml` | 0.1392 | - | - | - | - | no |
| 6 | step 1 with regularisation inside the network: dropout 0.2 before the head, stochastic depth (drop_path) 0.1 in the backbone | step 1 overfits (train RMSE 0.07, validation 0.12–0.16), and every change to the input so far (steps 3–5) made it worse, this fights the overfitting without touching the input | `configs/step6_regul.yaml` | 0.1309 | 0.1250 | 0.1536 | 0.1365 | **0.1386** | no |
| 7 | step 1 with the head fed by every stage of the backbone (avg + max pooling of all five stages, each normalised), not only the last | from the quality-assessment literature: HyperIQA, StairIQA and DocIQ fuse early and late stages, DocIQ's ablation found it the largest gain | `configs/step7_multistage.yaml` | 0.1319 | 0.1381 | - | - | - | no |
| 8 | ensemble: the mean of step 1 (768 px) and step 3 (1024 px), photograph by photograph | a single run moves by about 0.005 per fold, averaging two good models with partly different errors (different resolutions) cancels part of that | `configs/step1_mnv4s.yaml` + `configs/step3_1024.yaml`; `python scripts/oof.py models/step1_mnv4s models/step3_1024` | 0.1171 | 0.1212 | 0.1429 | 0.1183 | **0.1263** | yes |
| 9 | step 8 with test-time augmentation: each photograph also predicted mirrored left-right, the two averaged (`predict --tta`) | the networks were trained on mirrored photographs half the time, so the mirror is a second, equally valid view: a free ensemble inside each model | step 8's checkpoints; `python scripts/predict_folds.py models/<step> --tta --out models/<step>_tta` for both, then `python scripts/oof.py models/step1_mnv4s_tta models/step3_1024_tta` | 0.1178 | 0.1177 | 0.1412 | 0.1179 | **0.1251** | yes |
| 10 | step 9 with a linear probe before fine-tuning (LP-FT), in both members: 6 epochs of the head alone on the frozen backbone, then the same 12 epochs of fine-tuning | the head starts near zero, so its first gradients push the pretrained backbone around before the head knows what to read, a head trained first sends only useful gradients into it | `configs/step10_lpft_768.yaml` + `configs/step10_lpft_1024.yaml`; only the 768 px member was trained, without TTA, and compared with step 1 (`python scripts/oof.py models/step10_lpft_768 --against models/step1_mnv4s`: +5.2 SE worse, every fold worse); the probe reached 0.18–0.19 but the first fine-tuning epoch, at full lr, threw the head back to 0.20–0.29, so the advantage was lost; the 1024 px member was not trained | 0.1403 | 0.1321 | 0.1537 | 0.1268 | **0.1389** | no |
| 11 | step 1 at the photograph's own resolution, cut into tiles instead of shrunk and letterboxed: six 800 px tiles (3 along the long side, 2 along the short) that cover the whole photograph, one backbone for all, avg + max pooling over all tiles, one prediction per photograph; batch of 4 photographs with 4 batches accumulated per step (16, as in step 1); float16 | the label is the page's OCR error, and at 768 px the letters are 2.7x smaller than the camera recorded them; step 9 is much worse on the rarer cameras, a third of the test set against a tenth of the training set, and without a letterbox the network can no longer read the camera (and so the photographer) from the shape of the grey border; nothing is cut off, so the label stays true | `configs/step11_tiles.yaml`; fold 0 first, compared with step 1 in float16 on fold 0 (0.1288, `models/_ctrl_step1_fp16`): equal alone (-0.1 SE), as a third member of step 9 0.1178 -> 0.1134 (-2.0 SE); fold 1 then worse alone (0.1416 against step 1's 0.1269) and no gain in the ensemble (+0.4 SE); on the one rarer camera of fold 1 (aspect 0.56, one photographer) 0.1535 against step 1's 0.1047, overestimated by 0.05: at full resolution the network learns the camera's own pixels (sharpening, noise, JPEG), which the downscale had smoothed away, so it generalises worse to unseen cameras, the opposite of what was expected; stopped after two folds | 0.1284 | 0.1416 | - | - | - | no |
| 12 | lab 6: an ImageNet ResNet-18 from torchvision  | the lab's step: a wider, classic backbone (11.2 M weights against MNv4-S's 2.5 M) may see the fine blur differently | `configs/step12_resnet18.yaml`; `python scripts/oof.py models/step12_resnet18` | 0.1451 | 0.1243 | 0.1691 | 0.1442 | 0.1489 | no |

*Except for fp16, that we keep for the speed improvement.

**Selected submission:** step __, `submissions/<file>.csv`, public RMSE ____,
checkpoint `<path or link>`.
