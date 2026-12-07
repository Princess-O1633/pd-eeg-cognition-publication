# ISEF Parkinson's Cognition Microstate Rebuild

## Master implementation plan

**Status:** implementation specification, written before the clean rebuild  
**Primary goal:** produce a reproducible, defensible microstate pipeline with the highest legitimate statistical power for cognition within Parkinson's disease  
**Secondary goal:** generate leakage-safe microstate features for combined spectral-plus-microstate machine-learning model 
**Cohort currently available:** 100 PD participants with valid MoCA; 53 have MoCA < 26 and 47 have MoCA >= 26  
**Frozen EEG source:** the CAR/post-ICA `postICA###_raw.fif` files; ICA is not being repeated in this rebuild

---

## 1. Non-negotiable design rules

These rules govern every implementation decision.

1. **The old derived microstate outputs are invalid and will never be reused.**
   The old features, label arrays, configurations, p-values, AUCs, and canonical model copies came from mixed or incomplete backfitting runs.

2. **Source EEG is preserved.**
   The `postICA###_raw.fif` files, `participants.csv`, papers, and canonical-template source files remain unchanged. Every new artifact is written to a new versioned directory.

3. **K4 is the primary branch.**
   It retains all 100 PD subjects, uses a shared outcome-blind PD-wide A-D template, and is the first branch completed and validated.

4. **There is one backfitting implementation.**
   No “fast” and “final clean” engines will coexist. Core logic lives in one tested Python module; notebooks only configure, execute, summarize, and visualize it.

5. **The 30-ms rule is implemented once and tested.**
   At 250 Hz, 30 ms becomes `ceil(0.030 * 250) = 8` samples, or 32 ms in the sampled data. Backfitting will use Pycrostates' recursive short-segment reassignment with `min_segment_length=8`, no neighborhood smoother (`factor=0`), bad-annotation rejection, and edge rejection.

6. **All 100 subjects remain unless a hard technical failure makes analysis impossible.**
   Low GEV, unusual coverage, short or long durations, or an unfavorable result cannot be used to exclude anyone. Such values become QC warnings. Missing/unreadable files, incompatible channels, nonfinite data, or an unrecoverable segmentation error are fatal technical failures that stop the run rather than silently shrink the sample.

7. **Power is increased through reliability, not outcome-driven tuning.**
    We improve power by equal subject contribution, correct canonical alignment, deterministic computation, continuous MoCA, small prespecified hypothesis families, verified feature definitions, and leakage-safe modeling. We will not choose filters, K, exclusions, labels, smoothing, directions, or models according to which yields significance.


---

## 2. What is kept, archived, removed, and rebuilt

### 2.1 Files that remain authoritative

| Item | Action | Future use |
|---|---|---|
| `postICA###_raw.fif` for each participant | Keep unchanged and make read-only if practical | Sole EEG input to the rebuild |
| `participants.csv` | Keep unchanged | Joined only in the statistics/ML outcome layer |
| `Koenig2002.set` | Keep | Independent canonical A-D labeling for K4 only |
| Betrouni, Zhao, Guo, and Michel/Koenig PDFs | Keep | Methods and reporting references |
| Preprocessing/ICA QC records | Keep | Establish provenance of the frozen post-ICA files |

### 2.2 Old notebooks: archive, never execute

Create:

```text
microstateAnalysis/
└── archive/
    └── _pre_rebuild/
```

Move the following into that archive:

- `pipeline.ipynb`

- `Load_GFPExt.ipynb`

- `KmeansClustering.ipynb`

- `TemplateDerivitation.ipynb`

- `LabelingCanonical.ipynb`

- `Backfitting_K4.ipynb`

- every `Backfitting_Final_Clean_PDwide_K4*.ipynb`


The exact duplicates are preserved once in the archive and removed from the active working folder. The empty `Backfitting.ipynb` can be deleted after its checksum and zero-cell status are recorded.

### 2.3 Old derived data: remove from the active analysis

The safest operation on the Windows project is to rename the current derived directory:
```

Then create a completely new `rEEG\microstates_v2` directory. This prevents an old filename from being loaded accidentally.

The following old artifacts are not allowed in the rebuild:

- `backfitting_outputs\PDwide_K4_1-40Hz\` and all contents
- all old `labels_npz` files
- old temporal-feature, planned-feature, QC, failure, p-value, and AUC CSVs
- the old `backfit_config.json`
- the old canonical model copy saved inside the contaminated output directory
- the old `PDwide_K4_1-40Hz_koenig_labeled.fif`
- old GFP peak arrays because the K4 filter will change from 1-40 Hz to 2-20 Hz
- old subject-level maps because they were derived from the old peak arrays
- old PD-CN and PD-CI group templates
- old PD-wide final templates because the derivation used the outcome-defined group split
- old figures generated from any of those artifacts

These files may remain only in the clearly marked archive for forensic provenance. They cannot be copied into a new run or cited as clean results.

### 2.4 Code that is conceptually reusable but must be rewritten

| Old idea | New treatment |
|---|---|
| Loading post-ICA data and enforcing common channel order | Move into one tested loader |
| Equal GFP contribution per participant | Preserve, with a blinded availability check |
| Modified K-means with 100 initializations and seed 42 | Preserve |
| Two-level subject-to-group clustering | Preserve, but remove PD-CN/PD-CI splitting |
| Polarity-invariant Hungarian canonical matching | Preserve as a tested module |
| Transition matrices and entropy | Preserve after the core temporal parameters are validated |
| QC tables | Rewrite with correct quantities and no automatic outcome-linked exclusions |

### 2.5 Code that is discarded rather than repaired

- Both old backfitting engines
- The custom vectorized smoother
- The unused `exclude_short_microstate_runs()` function
- Any code that calculates features from labels different from the labels saved to disk
- Any code that writes into a shared non-versioned output folder
- Any code that carries `MOCA` or `impaired` into clustering files
- The PD-CN/PD-CI intermediate group-template derivation
- Seconds and milliseconds duplicates of the same duration in the analysis table
- The QC test that calls subject-clustering `GEV` “total_GEV”
- Any hard-coded exclusion list such as `sub-008`, `sub-018`, `sub-047`, or `sub-051`
- `max(AUC, 1-AUC)` and all full-dataset predictive AUC calculations

---

## 3. New project structure

Core algorithms will not live only inside notebooks.

```text
microstateAnalysis_v2/
├── README.md
├── CHANGELOG.md
├── environment/
│   ├── requirements-lock.txt
│   └── runtime_versions.json
├── config/
│   ├── common.json
│   ├── k4_primary_2-20Hz.json
│   ├── k6_zhao_1-30Hz.json
│   ├── statistics_plan.json
│   └── ml_plan.json
├── src/
│   └── pd_microstates/
│       ├── __init__.py
│       ├── paths.py
│       ├── config.py
│       ├── io.py
│       ├── preprocessing.py
│       ├── gfp.py
│       ├── clustering.py
│       ├── canonical.py
│       ├── backfit.py
│       ├── features.py
│       ├── sequence.py
│       ├── qc.py
│       ├── statistics.py
│       └── provenance.py
├── notebooks/
│   ├── 00_input_inventory_and_blinded_qc.ipynb
│   ├── 01_k4_gfp_extraction.ipynb
│   ├── 02_k4_subject_clustering.ipynb
│   ├── 03_k4_template_and_canonical_labeling.ipynb
│   ├── 04_k4_backfitting_and_qc.ipynb
│   ├── 05_k4_locked_statistics.ipynb

├── tests/
│   ├── test_io.py
│   ├── test_canonical.py
│   ├── test_backfit.py
│   ├── test_features.py
│   ├── test_transitions.py
│   └── test_run_integrity.py
└── runs/
    ├── k4_primary/
    ├── k4_sensitivity/
    └── ml/
```

Each run directory contains its configuration, source-file hashes, package versions, subject manifest, template hash, canonical mapping, features, QC, figures, logs, and completion marker. A new run never overwrites an existing run.

---

## 4. Frozen primary K4 configuration

| Component | Locked value |
|---|---|
| Cohort | All 100 PD participants with technically valid post-ICA EEG |
| Outcome visibility | None until the statistics stage |
| Channels | Same ordered set of 60 EEG channels for every subject |
| Sampling rate | 250 Hz |
| Reference | Common average reference, explicitly verified/reapplied in the centralized loader |
| Analysis filter | 2-20 Hz |
| Data rejected | MNE annotations beginning with `bad`; edge segments rejected during backfitting |
| GFP sampling | Equal number of eligible GFP peaks per subject |
| Maximum target | 1,000 peaks per subject |
| Minimum GFP-peak distance | 10 samples = 40 ms, frozen before outcome analysis |
| GFP amplitude screen | Peaks above the prespecified per-subject 2-SD GFP rule are removed before equal sampling |
| Subject-level K | 4 |
| Group-level K | 4 |
| Modified K-means initializations | 100 |
| Seed | 42, with deterministic subject-specific derived seeds |
| Template cohort | All PD participants pooled without MoCA-defined groups |
| Canonical template | Koenig 2002 A-D |
| Backfit smoothing factor | 0 |
| Minimum segment length | 8 samples = 32 ms at 250 Hz |
| Bad annotations | Rejected |
| Recording edges | Rejected |
| Primary duration policy | Full technically usable recording for maximum feature precision |
| Duration sensitivity | First fixed 120 seconds, defined before outcome testing |

The GFP availability notebook will run without MoCA and determine whether all subjects still have at least 1,000 eligible peaks after the 10-sample distance and 2-SD screen. If not, the common peak count is reduced once, before any outcome is loaded, to the largest prespecified round count that every subject can supply. No subject is excluded merely to preserve 1,000 peaks.

---

## 5. Phase-by-phase K4 implementation

## Phase 0 — Archive and freeze inputs

### Changes

- [ ] Rename the old derived `microstates` directory to the invalid archive name.
- [ ] Move the old notebooks into the dated archive.
- [ ] Compute SHA-256 checksums for every archived notebook and current source EEG file.
- [ ] Create `INVALID_FOR_ANALYSIS.md` explaining the mixed-run contamination and unused short-run function.
- [ ] Create a new project and run root.
- [ ] Record Python, MNE, NumPy, pandas, SciPy, scikit-learn, statsmodels, Matplotlib, and Pycrostates versions.
- [ ] Pin the environment used for the clean run.
- [ ] Create a source manifest containing subject ID, path, checksum, file size, and modification time.

### Validation gate

- Exactly 100 expected PD source files resolve.
- No derived file from the archived directory appears in a new configuration.
- The new output root is empty before the first run.
- Every run refuses to start if its requested output directory already exists.

## Phase 1 — Blinded EEG inventory and centralized loader

### Loader behavior

For each subject:

1. Load `postICA###_raw.fif` without modifying the source.
2. Pick EEG channels only.
3. verify the exact 60-channel set.
4. Reorder channels to the frozen reference order.
5. Confirm channel types and montage.
6. Check for NaN, infinity, flat channels, duplicate names, or zero variance.
7. Record raw duration, annotated-bad duration, usable duration, sampling rate, and filter metadata.
8. Apply or reapply common average reference using the same 60 channels.
9. Verify that the across-channel mean at every tested time point is numerically near zero.
10. Create an in-memory branch copy and filter it to 2-20 Hz.

### Important changes from the old loader

- It will not load `participants.csv`.
- It will not create `impaired`.
- It will not save MoCA into GFP `.npz` or JSON files.
- It will not silently drop extra EEG channels. Any mismatch is reported and must be resolved consistently.
- Reference and filtering happen in one function used by extraction and backfitting.
- It will record usable duration rather than assuming `raw.n_times / sfreq` is all analyzable.

### Validation gate

- All 100 files load.
- All contain the same 60 EEG channels in the same final order.
- All are 250 Hz or are handled by one documented resampling rule.
- CAR verification passes.
- The 2-20 Hz filtered data are finite.
- Every subject has sufficient usable data for the primary K4 run.
- A blinded QC report is reviewed before proceeding.

## Phase 2 — GFP extraction

### Algorithm

1. Load each subject through the K4 loader.
2. Extract GFP peaks only from samples not rejected by bad annotations.
3. Use a 10-sample minimum distance.
4. Compute the GFP amplitude distribution within that subject.
5. Remove peaks above the locked 2-SD amplitude threshold.
6. Record counts before and after the amplitude screen.
7. Determine the common sample count without opening outcomes.
8. Sample that exact count without replacement.
9. Use a deterministic seed derived from global seed 42 and subject ID.
10. Save only peak arrays, channel order, extraction settings, source hash, and technical counts.

### Outputs

- One peak array per subject
- One technical metadata JSON per subject
- Cohort peak-count QC table
- Common peak count used
- Extraction configuration hash
- `_SUCCESS.json` only after all 100 arrays validate

### Validation gate

- Every array has shape `(60, common_peak_count)`.
- Every array contains finite values.
- Channel order is identical.
- No array contains MoCA or group labels.
- Re-running extraction with the same seed produces identical hashes.
- Different subjects do not accidentally receive the same sampled array.

## Phase 3 — Subject-level K4 clustering

### Algorithm

- Fit one `ModKMeans(n_clusters=4)` model per subject.
- Use 100 initializations and deterministic subject-specific seeds.
- Fit only the subject's equally sampled GFP maps.
- Save four maps, the model, convergence information, and correctly named subject-level clustering GEV.
- Do not use a GEV threshold for exclusion.

### Changes from the old notebook

- Remove K=5 and K=6 from the primary K4 notebook.
- Remove MoCA and `impaired` columns.
- Remove any logic that changes K based on its apparent relationship with cognition.
- Make all saves atomic: temporary file first, then rename only on success.

### Validation gate

- Exactly four finite maps exist per subject.
- Each map has 60 channels and nonzero spatial variance.
- Exactly 100 subjects complete.
- Every model can be reloaded.
- The saved map arrays agree with the model centers.

## Phase 4 — Outcome-blind PD-wide template

### Replacement for the old group derivation

The old path:

```text
PD-CN subject maps -> PD-CN template
PD-CI subject maps -> PD-CI template
both group templates -> final PD-wide template
```

is deleted. It exposes template derivation to the outcome grouping.

The new path is:

```text
all subject K4 maps
        |
        v
400 equally weighted maps
        |
        v
one outcome-blind PD-wide K4 template
```

Each participant contributes exactly four subject maps, so no participant or MoCA group dominates the final template.

### Stability analysis

- Bootstrap participants, not individual maps.
- For each bootstrap, include all four maps from each sampled participant.
- Refit K4.
- Align bootstrap maps to the full template using polarity-invariant Hungarian matching.
- Save map-wise spatial correlations, label-assignment frequencies, and matching margins.
- Use stability as a reporting and interpretation gate, not as a reason to tune until a preferred state appears.

### Correct GEV naming

The GEV from this stage will be named `second_level_subject_map_GEV`. It will never be described as continuous EEG signal GEV.

### Validation gate

- The final model has four maps and 60 channels.
- All 100 subjects contributed equally.
- No outcome file was opened.
- Bootstrap stability results are complete.
- Template and configuration hashes are recorded.

## Phase 5 — Canonical A-D labeling

### Algorithm

1. Load the frozen PD-wide K4 model.
2. Load Koenig K4 A-D maps.
3. Normalize old channel aliases such as T3/T4/T5/T6 to T7/T8/P7/P8.
4. Select the documented common-channel subset.
5. Compute signed and absolute spatial-correlation matrices.
6. Use absolute correlation for polarity invariance.
7. Use Hungarian one-to-one assignment.
8. Calculate each assignment's margin over the next-best canonical match.
9. Apply A-D names directly to the model object.
10. Save one canonical model, mapping JSON, full matrices, diagnostic figure, and bootstrap label-stability table.



### Validation gate

- Labels are exactly `A`, `B`, `C`, `D`, once each.
- The mapping round-trips after saving and reloading.
- The canonical model's map order matches the saved JSON.
- A synthetic permuted/polarity-flipped template test recovers the known mapping.

## Phase 6 — One validated backfitting engine

### Completion behavior

- A subject failure is logged with its full traceback.
- The cohort table is not declared final if any expected subject is missing.
- A partially completed directory cannot be resumed as if it were a fresh run.
- Resuming must validate every existing subject artifact against the same hashes.
- Final CSVs are written only after the complete list of 100 subject rows passes validation.

### Validation gate

- Every labeled run, excluding `-1`, is at least 8 samples.
- The minimum empirical duration is therefore at least 32 ms.
- Saved labels reproduce the saved duration, occurrence, coverage, and transition values.
- State coverages plus unlabeled fraction sum to approximately one.
- State GEV values sum to `total_signal_gev`.
- Occurrence is verified as segment count divided by valid recording time.
- Re-running a subject produces identical labels and features.
- All 100 subjects complete before `_SUCCESS.json` is created.

## Phase 7 — Technical QC without result-driven exclusions

### Fatal technical failures

These stop the run and require repair:

- missing or unreadable source file
- unresolved channel mismatch
- nonfinite EEG data
- insufficient usable recording under the locked eligibility rule
- clustering or backfitting exception
- missing state or corrupted label file
- mismatch between saved labels and computed features
- configuration, source, or template hash mismatch

### Warning-only flags

These are retained in the analysis:

- low `total_signal_gev`
- very low or high coverage for any state
- high unlabeled fraction
- unusual duration or occurrence
- a state with near-zero coverage
- extreme transition or entropy values
- a value outside a robust cohort range


### Required QC figures

- Final canonical A-D topographies
- Canonical correlation matrix
- Bootstrap map-stability distributions
- Cohort distribution of continuous-signal GEV
- Coverage, duration, and occurrence distributions by state, with no MoCA grouping yet
- Unlabeled fraction and usable-duration distributions
- Five deterministic example segmentations
- Every warning-flagged segmentation
- Exact 8-sample minimum-run verification plot/table


### Features to Test!

PD-CI (Parkinson's Disease Cognitively Impaired) vs. PD-CN (Parkinson's Disease Cognitively Normal) T-Test and Spearman between group for significance (*** indicates important feature and test for correlation)
- Increased Occurence of Microstate A***
- Increased Occurence of Microstate C *** Important
- Decreased Occurence of Microstate B
- Increased  Duration of Microstate B
- Increased  Duration of Microstate C***
- Increased Coverage of MS - A
- Decreased coverage of Microstate B
- Decreased Transition Probability MS D --> MS B
- Increased Transition Probability MS D --> MS A***

Outcome:
MoCA-defined `<26` versus `>=26`, clearly labeled as cognitively impaired vs cognitively normal



## 11. Implementation order and stopping gates

We will not write the entire project and then discover a failure at the end.

### Milestone 1 — Clean foundation

Deliver:

- archive manifest
- new directory skeleton
- pinned environment
- centralized blinded loader
- 100-subject input QC
- unit tests for CAR, channels, and configuration

**Stop if:** the 100-source-file or 60-channel assumptions fail.

### Milestone 2 — K4 maps

Deliver:

- clean 2-20 Hz GFP arrays
- subject-level K4 models
- outcome-blind PD-wide K4 template
- bootstrap stability results
- canonical A-D assignment


### Milestone 3 — K4 temporal features

Deliver:

- one completed backfit run
- 100 saved label arrays
- full temporal/GEV table
- QC warnings
- feature-reproduction tests
- locked K4 feature table

**Stop if:** any subject is missing, saved labels do not reproduce features, or the 8-sample rule fails.



## 13. Immediate next action

The first implementation task is **Milestone 1**, not another statistical test:

1. quarantine the old microstate-derived tree;
2. build the new project structure;
3. implement the outcome-blind centralized loader;
4. audit all 100 post-ICA files for channels, CAR, sampling rate, usable duration, and annotations;
5. write the initial unit tests;
6. freeze the K4 configuration before extracting a single new GFP peak.

Only after this gate passes will the new 2-20 Hz K4 extraction begin.

---

## Technical reference

Pycrostates documents `min_segment_length` in samples, recursive reassignment of shorter segments, `factor=0` as no neighborhood smoothing, and occurrence as segments per second:

- https://pycrostates.readthedocs.io/en/latest/api/generated/pycrostates.cluster.ModKMeans.html
- https://pycrostates.readthedocs.io/en/latest/generated/auto_tutorials/segmentation/00_segmentation.html

