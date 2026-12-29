# Same lungs, different trees

[![Tests](https://github.com/dsugurtuna/rider-airway-audit/actions/workflows/tests.yml/badge.svg)](https://github.com/dsugurtuna/rider-airway-audit/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25367789.svg)](https://doi.org/10.5281/zenodo.25367789)

Scan the same person twice on the same day. Does an AI model trace the same airway tree inside their lungs? And what happens when the scan is saved with thicker slices?

I tested this on 26 people from a public lung CT collection. Each person was scanned twice, about eight minutes apart. Each scan was rebuilt six ways: three slice thicknesses (1.25, 2.5 and 5 mm) and two image filters, one sharp and one soft. That makes 312 scans. I ran the same public airway model on every one of them and measured how much airway it found inside the lungs.

The short answer: 2.5 mm slices hide about a quarter of the tree, 5 mm slices hide about three quarters, and breathing moves a good part of what is left.

Want it all on one page? The [technical summary](docs/TECHNICAL_SUMMARY.md) has the data, the rules, what changed on the way and the outcome.

There is also a paper: [Slice Thickness and Breath Depth Drive Deep-Learning Airway Tree Measurements on Same-Day Repeat Chest CT](https://doi.org/10.20944/preprints202612.2954.v1). It's a preprint, so nobody has peer reviewed it yet.

![The same airway tree at three slice thicknesses](figures/fig1_three_trees.png)

## What I found

### 1. Thicker slices hide the small airways

Going from 1.25 mm to 2.5 mm slices, the model found 26% less airway inside the lungs (median). All 23 people whose scans covered the same area lost some, and 22 of them lost more than 15%. At 5 mm, 74% of it was gone.

### 2. Airway volume won't warn you

Over the same step to 2.5 mm, airway volume fell by only 2.5%. The big airways hold most of the volume, and they are still there. The loss sits in the small branches. So a volume number can look fine while the tree is shrinking. At 5 mm the volume falls too, by 20%, but by then most of the length is gone.

![Volume barely moves while length falls](figures/fig2_volume_vs_length.png)

### 3. Thick slices lose branches. They don't invent them.

Of the small branches (under 2.5 mm wide) that the model found on 2.5 mm slices, 98% were also there on 1.25 mm slices. The other way round, only 76% made it. Thicker slices take branches away. They don't add new ones.

### 4. The image filter barely matters

Switching between the sharp and the soft filter changed the airway length by a median of 2.4%. About 97% of the small branches matched. I could compare the filters fairly in 8 people, whose two versions covered the same area. Eight people is a small check.

### 5. Breathing matters more than you would think

People did not always take the same breath for the two scans. When their lungs held about the same air (within 5%), the airway length changed by a median of 3.5%. When the air differed by 5 to 15%, it changed by 13%.

A 10% deeper breath showed about 12% more airway. If the lung simply stretched, you would expect about 3%. My best guess is that a deeper breath widens small airways just enough to bring more of them into view. Earlier work backs this up: a deeper breath widens the airways, and the small ones most ([Petersen et al., 2014](https://doi.org/10.1007/s00330-014-3261-3)). Differences in breath explain about two thirds of the change between the two scans.

![A deeper breath shows more airway](figures/fig3_breath.png)

### 6. One thin scan can predict the thick-slice loss

I averaged thin slices into thick ones on the computer and ran the model again. The simulated loss matched the real one: 26.6% against 26.3% at 2.5 mm, and 73.9% against 74.1% at 5 mm. For every one of the 26 people, the two were within 8 points.

Put side by side, the causes look like this:

![What moves the airway number](figures/fig4_what_moves_it.png)

## The verdict, by my own rules

I wrote down the rules and thresholds before I downloaded the scans for this study, and locked the files with hashes. After the three pilot people I made three changes. Each one was written and hashed before the step it covers, and no threshold moved. The [technical summary](docs/TECHNICAL_SUMMARY.md#three-changes-and-why) lists them.

Two honest notes. The lock lives in this repo's history, and the repo only went public on 18 December, after the analysis. So this is a locked protocol, not a public pre-registration. And I had measured five of these 26 people once before, in an earlier pilot that I withdrew. Its code is in [delta-read](https://github.com/dsugurtuna/delta-read).

Under those rules, slice thickness came out as sensitive. The 26% loss is well past my 15% line.

The repeat scans came out as inconclusive. To compare branches between two scans, I first had to line the scans up. My check on that alignment was strict, and only 11 of 22 people passed it. I had asked for at least 15. (One more person was set aside by the rules because their breath differed by more than 15%.) So the formal outcome is inconclusive, and I am leaving it that way.

It is a close call, too. My repeatability number for airway length came out at 19.3%, just under my 20% line for unstable. Leave out the three people whose files needed repair (more on that below), and it becomes 20.3%. Count the one person whose breath differed by more than 15%, and it is 21.5%. Breathing explains why it sits on the edge. With the same breath, this number is 11%. With a different breath, it is 29%.

Where the alignment did pass, about 90% of the small branches (under 2 mm) turned up again in the second scan. By chance you would expect about 1%.

I set up the alignment on three pilot people first, so the repeat-scan verdict uses only the other 23. The pilot three are reported on their own.

## One more thing, found after the rules were locked

While writing this up, I tried one simple fix for the breathing problem: divide the airway number by the lung volume of the same scan. It roughly halves the noise between the two same-day scans. For airway length, the repeatability number drops from 19% to 8%. For airway volume, it drops from 14% to 9%. Dividing by lung size alone (the cube root of the volume, which is all that pure stretching would need) only brings length down to 14%.

That puts airway length below my 12% line for stable. But I found this after locking the rules, so it does not change the verdict. Treat it as a lead to test on new scans, not as a result.

![Dividing by lung volume halves the breathing noise](figures/fig5_lung_volume_fix.png)

## Why this matters

Routine scans are not all alike. In one large lung fibrosis study, slice thickness ranged from 0.5 to 5 mm and breathing was not spirometry controlled ([Thillai et al., 2024](https://doi.org/10.1164/rccm.202311-2185OC)). Airway measures from scans like these are used to track lung disease.

Picture a first scan at 1.25 mm and a follow-up at 2.5 mm. On paper, the airway tree shrinks by a quarter. Nothing changed in the patient. A deeper breath on the day of one scan can add another 10% or so.

Three habits help:

- Compare scans that have the same slice thickness.
- Report lung volume next to every airway number, or divide by it.
- Report airway length or branch count, not just volume.

If you can't match the slice thickness, simulate it. Averaging thin slices is cheap, and here it predicted the real loss well.

## How it was done

- Data: RIDER Lung CT, version 3 (released June 2024), from The Cancer Imaging Archive. 26 of its 32 people had exactly two same-day scans with all six rebuilds. That is 312 series, about 24 GB. One hospital, one scanner maker (GE).
- Model: the lung airway model from TotalSegmentator: an nnU-Net trained with Skeleton Recall loss on 282 scans. I ran it on each full scan, without its usual lung crop, so crop differences could not creep in.
- Measurement: each airway mask became a centre line. I measured the length of the part inside the lungs, past the main bronchi. Two branches count as a match when at least half of one lies within 1.5 mm of the other.
- Repeat scans: lined up using CT intensities and a lung outline from a separate model. The airway masks never touched the alignment.
- Computer: one Mac mini, about a day of running. No training, no cloud GPUs.

Two details for anyone who works with CT:

- Archive repairs: 22 of the 276 series I downloaded held two scan passes inside one series, or mixed two slice thicknesses. I kept the main pass with a fixed rule, written down before running the model. Every result is reported with and without those three people. Only the close call above changes.
- Resampling: when the spacing is more than three times uneven (`ANISO_THRESHOLD = 3`), nnU-Net resamples along z with nearest neighbour (`order_z = 0`). That would treat thin and thick scans differently. So every scan was first moved onto the model's own grid (1.0 x 0.703 x 0.703 mm) the same way, with plain linear interpolation, and the code checks that nnU-Net's own resampling stays off. I compared both routes on the pilot before choosing.

## Limits

- One hospital, lung cancer patients, one scanner maker, one AI model, 26 people.
- The scan times come from de-identified file headers. "About eight minutes apart" is what the headers say (5 to 14 minutes).
- Turning up again in a second scan means consistent, not correct. Nobody traced these trees by hand.
- This is research, not clinical advice. Do not use it for a patient.

## What's in here

| Path | What it is |
| --- | --- |
| `docs/TECHNICAL_SUMMARY.md` | The whole study on one page, in plain English |
| `PROTOCOL_LOCKED_2026-12-17.md` | The rules, written before this study's downloads |
| `PROTOCOL_AMENDMENT_1` to `3` | Three changes, each locked before the step it covers |
| `PROTOCOL_SHA256.txt` | Hashes of the protocol, manifest and scripts at lock time |
| `manifest_26patients.json` | The exact 312 series used |
| `code/` | Every script, as it ran |
| `tools/make_run_folder.py` | Sets up a folder where you can run it all again |
| `tests/` | Checks the hashes, the numbers above and the measuring code |
| `results_full/` | Result tables for all 26 people |
| `results_pilot/control_common_grid/` | The resampling comparison on the pilot |
| `data_full/*.json`, `data_full/*.jsonl` | Download checks and model run logs |
| `figures/` | The figures above, made by `code/make_readme_figures.py` |

In the tables, measurement A is the six rebuilds of one scan, B is the repeat scan, and C is the simulation.

The decision labels in the protocol are in Turkish. KARARLI means stable, DUYARLI sensitive, ARA in between, KARARSIZ unstable and SONUÇSUZ inconclusive. The [technical summary](docs/TECHNICAL_SUMMARY.md#words-in-the-files) lists the rest.

To check that the locked files are unchanged:

```bash
shasum -a 256 -c PROTOCOL_SHA256.txt
```

To check the numbers too, install the packages below and run `python -m pytest`. It takes about a minute and needs no scans.

## Run it yourself

You need Python 3.12, about 45 GB of free disk and a day of computer time. The scripts use the Apple GPU (`mps`) when they find one and the CPU otherwise, which is much slower.

The scripts in `code/` are locked, and they still hold the folder names of my Mac. So one command copies them to a new folder and changes only those names. Your results land there too. The locked files and my tables stay as they are.

```bash
pip install -r requirements.txt pytest
python tools/make_run_folder.py
cd run
```

Get the two TotalSegmentator models (the airway model and the lung lobe model):

```bash
TOTALSEG_HOME_DIR=$PWD/totalseg_home python -c "from totalsegmentator.libs import download_pretrained_weights as d; d(117); d(291)"
```

Then run the scripts one by one, for example `python code/download_pilot.py`. I ran the scripts in this order:

1. `build_manifest.py` picks the 26 people and their 312 series. You can skip it, because the list is already in the folder. To make it again, put the [TCIA digest file](https://www.cancerimagingarchive.net/wp-content/uploads/RIDER-Lung-CT_v3_20240625-nbia-digest.xlsx) there first.
2. `download_pilot.py` downloads the three pilot people.
3. `run_inference.py` runs both models on the pilot.
4. `measure_a.py`, `measure_b.py` and `measure_c.py` hold the three measurements and ran on the pilot first. `tree_world.py` turns masks into trees.
5. `run_reg_parallel.py`, `audit_pilot_details.py` and `make_pilot_report.py` check the pilot.
6. `control_common_grid.py` compares the two resampling routes.
7. `download_remaining23.py` downloads and checks the other 23 people.
8. `convert_filtered_22.py` repairs the 22 series.
9. `run_full_291.py` finds the lung lobes for the 23.
10. `run_full_117_common.py` runs the airway model on all 416 scans (312 real, 104 simulated).
11. `run_full_measure_b.py` compares the repeat scans.
12. `run_full_measure_ac.py` compares the rebuilds and the simulation.
13. `make_full_report.py` writes the long technical report (in Turkish).
14. `make_readme_figures.py` draws the figures in this README.

## Credits

- RIDER Lung CT: Zhao B, Schwartz LH, Kris MG, Riely GJ. *Coffee-break lung CT collection with scan images reconstructed at multiple imaging parameters*, version 3. The Cancer Imaging Archive. [doi:10.7937/k9/tcia.2015.u1x8a5nr](https://doi.org/10.7937/k9/tcia.2015.u1x8a5nr). Data descriptor in Scientific Data (2024): [doi:10.1038/s41597-024-04085-3](https://doi.org/10.1038/s41597-024-04085-3). CC BY 4.0.
- TotalSegmentator: Wasserthal J, et al. Radiology: Artificial Intelligence, 2023. [doi:10.1148/ryai.230024](https://doi.org/10.1148/ryai.230024)
- nnU-Net: Isensee F, et al. Nature Methods, 2021. [doi:10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z)
- Skeleton Recall loss: Kirchhoff Y, et al. ECCV 2024. [arXiv:2404.03010](https://arxiv.org/abs/2404.03010)
- Thillai M, et al. American Journal of Respiratory and Critical Care Medicine, 2024. [doi:10.1164/rccm.202311-2185OC](https://doi.org/10.1164/rccm.202311-2185OC)

To cite this work, please use the paper: Tuna U. *Slice Thickness and Breath Depth Drive Deep-Learning Airway Tree Measurements on Same-Day Repeat Chest CT*. Preprints.org, 2026. [doi:10.20944/preprints202612.2954.v1](https://doi.org/10.20944/preprints202612.2954.v1). GitHub's "Cite this repository" button gives the same details. The code and tables are archived on Zenodo: [doi:10.5281/zenodo.25367789](https://doi.org/10.5281/zenodo.25367789).

The code is MIT licensed. The result tables come from RIDER Lung CT (CC BY 4.0), so please credit the collection if you use them. No scan images are stored here.
