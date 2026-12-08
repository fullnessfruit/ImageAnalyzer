# Sample ground truth

[labels.json](labels.json) records what reviewers identified in each image under `sample/`. Each image has one entry. A person or character can appear in that entry only once. Labels record observations from the image independently of the model's predictions.

| Field | What the checker or reviewer uses it for |
|---|---|
| `people`, `characters` | Confirmed subjects visible in the image. The checker reports missed characters as diagnostics. |
| `imageNotes`, `subjectNotes` | The medium, capture conditions and scope of the review for the whole image, or a particular subject's pose and location. |
| `ocr`, `optionalOcr`, `absentOcr` | Text that must be detected, visible text the current recognizer may miss, and text whose detection counts as a false positive. `ocrText` describes the printed spelling or line layout. |
| `faceChecks`, `faceCheck: "skip"` | Faces the regression check must recognize, or an explicit skip for a body-identification image with little visible face. Listing someone in `people` alone does not require face recognition. |
| `absentWeakFaces` | Identities that must not appear in `facesWeak`. Use alongside `faceChecks` when the model identifies one face correctly but assigns the same identity to a different face. |
| `absentNames`, `absentCostumes` | Registered names that must be absent from the broker's `found` result, and registered outfits whose detection is a false positive. The checks are independent even when a character and an outfit share a name. |

Fifteen images use `absent: "allCatalogedSubjects"`. This covers every person and character explicitly listed in `subjectCatalog`, including two people whose names appear only as printed text in the QMa image. It makes no claim about unregistered subjects or other text. The 118 entries in `images` have partial labels. Another 23 photos and contact sheets from the X-post investigation appear in `unlabeledImages` and have no confirmed face or character labels. A missing annotation alone cannot establish absence. The investigation notes are in `x-investigation/gamers-README.md` and `x-investigation/current-README.md`.

## Sample provenance

Reviewers compared the images with two earlier Claude session records, the user's identifications and the experiment notes. In `HT8Ro88agAAdTWa.jpg`, the user identified a registered performer seen from behind. It is a body-identification sample. Files `c02.png`, `c02a.png`, `c02s.png`, `chara_01_*` and `face_01_*` are character illustrations. File `c02cv.png` is a photograph of the character's voice actor. The character reference drawings and the files `G0e2w21aEAA6Ndl.png` and `HFEmpdcbAAAfbRb.jpg` also occur in the registered gallery. **Exclude these duplicates from independent evaluation.** Additional labels come from visible people, text and positions. Unconfirmed identities remain blank.

The files in `ocr-replay/` are copies used to compare OCR speed and accuracy on production images. The search list in `bench.cjs` supplies test inputs. Actual text and confirmed absences are recorded separately in `images`. Some scenes contain none of the requested words, while others include a small cast list.

One subdirectory of `keyword-absent/` contains three Onimai merchandise images and one GUILTY GEAR prize image from Raffle_info. They are negative controls for a short kana query. The first two are byte-for-byte copies of `HVIsytPaAAAvC-k.jpg` and `HVIs0Kta8AEx4ZK.jpg`. Run `npm run ocr:samples` to check that all four reject the absent query and that the printed Japanese word for “acrylic” is still detected where it occurs. The two investigation notes record source URLs and hash comparisons.

## Character gallery comparison

Three paths in `trainingMedia` are gallery references for Ayumu Uehara. They show a plush toy, a stylized merchandise illustration and a figurine. The solo jacket photo in `trainingMedia` is a registered face reference and is excluded from independent face evaluation.

The gallery comparison used eight independent sample images and seven explicit negatives. It tested four original illustrations, seven illustrations after additions, and ten references after adding the three other media. Each configuration detected the same seven identifiable views, missed the rear view in `kv01.jpg` and rejected all seven negatives. The highest negative score rose from 0.704 with seven references to 0.737 with ten. The extra media yielded no additional detections on these samples. Their value and false-positive risk require queries showing actual toys, merchandise and figurines.

## OCR regression cases

- In `XJt75abr9IYTRIQa.jpeg`, the small curved logo reads `Nijigasaki`. Scores were 0.022 on the original, 0.026 at a higher detection scale and 0.022 on a separately cropped logo enlarged threefold. All fall below 0.5. The Latin-script label remains required in `ocr`. The recognizer finds the Japanese spelling elsewhere in the same image.
- In `HG-AYKEbAAAVL5o.jpg`, upright Japanese characters are stacked vertically. Keeping columns separate and scoring several possible character counts recovers all eight queries. On the card in `HUp3BAfbkAE98jj.jpg`, entire English words are rotated. Conditional 270-degree detection recovers all nine. The card reads `AYASE ELI`, so its OCR label is `Ayase Eli`.
- The angled `μ's` logo in `HUvY-rIbsAAA4Fk.jpg` scores about 0.045. Detection finds the box, but the lattice probability for `μ` is low. Rotating the crop by ±10–20 degrees did not improve it. The label remains required. In an earlier run of 32 positive and negative images, the two missed terms were this logo and the Latin-script `Nijigasaki` logo. No `absentOcr` query produced a false positive in that subset. Identity and costume exclusions are checked separately.

## Face and merchandise regression cases

`HXixfFPacAEn179.jpg` (2048×1536) and `HXi_frxa4AAjDow.jpg` (1304×978) show the same ANIMAX booth. The life-size standee on the right has the performer's portrait and the base carries the printed name. Both resolutions have positive `people`, `faceChecks` and `ocr` labels. The model confirms the high-resolution face at 0.6074 and the 35×40-pixel face at 0.5637 after the enlargement retry. It still misses the printed name in both images.

`HVHrU8Ea0AA6-hf.jpg` and `HVHrYBSaEAAfF1o.jpg` show the nine illustrated characters of μ's and Aqours respectively. In the second display, the badge for You Watanabe is third from the right on the lower row, blurred behind reflective packaging. Three files, `HS9g4HvaUAA8-_w.jpg`, `HVEjx9aagAAZ9i4.jpg` and `HVDaSCVbAAAAj7N.jpg`, plus the two Onimai images, are negative controls for registered people, characters and outfits. On `HVIs0Kta8AEx4ZK.jpg`, a competing Japanese-model reading in the same region rejects a short kana query once mistaken for part of “acrylic card.” `HVIsytPaAAAvC-k.jpg` also carries the absent-query label. Unrelated faces in `HVDaSCVbAAAAj7N.jpg` and `HVEjx9aagAAZ9i4.jpg` scored 0.3064 and 0.4875 against the same registered person, below the per-person weak floor of 0.49.

| Face checks | Expected result |
|---|---|
| `GPEWXlGacAEbFX_.jpg`, `GxFC_2taEAAGcnS.jpg`, `HEvAW_2bIAIytUw.jpg`, `HFMLrhZasAAVHyV.jpg` | Reject the previously misassigned weak identities. |
| `HG-AYKEbAAAVL5o.jpg`, `HG-Zdh2bIAA21aA.jpg`, `HKchRkqbMAASXom.jpg` | Keep the confirmed performer and reject the weak match to the same identity on someone else's face. The profile in `G67t3HDbkAAcOh2.jpg` is also a required detection. |
| `HV3Xb71akAAIqN_.jpg`, `HWFe9z9awAAOhV_.jpg` | The right-hand face in the first image scored 0.5047 against an absent person. The event photo scored 0.5226 against a different absent person and appeared as identical bytes in two oricon posts. Check both with `absentNames`. |
| `HWADp7haYAAUJO_.jpg`, `HWADrAhbIAAsd8U.jpg` | The top-left portrait on the merchandise notice is a user-confirmed positive, scoring 0.5244 in the smaller image. Check both sizes with `faceChecks` alongside the two preceding negatives when changing thresholds. |
| `HWADrgobgAA5E55.jpg`, `HWADsFZaAAAlB2I.jpg` | The remaining two images from that post show only Love Live! character illustrations. The photographed performer is absent. |

Run `npm run samples:labels` to validate name references and the image inventory. Run `npm run samples:labeled -- <filename>` to compare predictions for one image with its face and OCR labels. Medium and rear-view annotations describe what the image contains regardless of whether inference succeeds.

The Repotama publisher photo and X article card are two encodings of the same group photograph. Both versions of the Repotama photo require a positive face check. The Shamoto Haruka card has a scene annotation for the rightmost performer, whose 23×29-pixel face remained unrecognized in enlarged crops. The two solo portraits labeled with other people also check that the target performer is absent. The Tobu poster shows the same performer in four panels. KPF and Kokorootoya lettering is labeled separately from people.
