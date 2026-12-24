# Technical summary

The locked protocol and its three changes are long, and their decision labels are in Turkish. This page says the same things in plain English. If the two ever differ, the locked files count.

## The question

One public AI model traces the airways on lung CT. Does it give the same tree when:

- **A.** the same scan is rebuilt with other slices or another filter?
- **B.** the same person is scanned again a few minutes later?
- **C.** thin slices are averaged on a computer to stand in for real thick ones?

## Data

- RIDER Lung CT, version 3 (June 2024). 32 people, one hospital, GE scanners.
- I kept everyone with exactly two scans on one day, each rebuilt in all six ways. That left 26 people and 312 series.
- Six people were left out. Three had three scans on one day, one had scans on different days, and two had double or missing rebuilds.
- A fair comparison needs two rebuilds that cover the same area. 23 people had that for 1.25 against 2.5 mm slices, and 8 had it for the sharp against the soft filter. Those were the main groups. All 26 are reported next to them.

## How one number is made

1. Move the scan onto the grid the model was trained on (1.0 x 0.703 x 0.703 mm) with linear interpolation. nnU-Net's own resampling stays off, and the code checks that it does.
2. Run the airway model on the whole scan: TotalSegmentator's lung airway network (`Dataset117`), an nnU-Net trained with Skeleton Recall loss. One fold, no mirroring.
3. Keep the area that all six rebuilds share, then the largest connected tree.
4. Thin the mask to a centre line, cut off short spurs and count the branches down from the trachea.
5. Add up the length of every branch past the main bronchi. This is the airway length used everywhere.
6. Two branches match when at least half of one lies within 1.5 mm of the other. I check both directions.
7. The person is the unit. For A and C, the two scans of one person are averaged first.

For B, the two scans are lined up with CT intensities and a lung outline from a second model (`Dataset291`). The airway and vessel masks never touch the alignment.

## The rules, written before the download

| | Stable | Not stable | Anything else |
| --- | --- | --- | --- |
| **A. Rebuilds** | Length changes by less than 8% and at least 85% of small branches match, for slices and for filters | Any length change of 15% or more, or any match under 75% | In between |
| **B. Repeat scans** | Repeatability under 12%, at least 75% of small branches match, 45 points above chance, and at least 15 people pass the alignment check | Repeatability of 20% or more, or a match under 55% in at least 15 people who pass | Inconclusive |
| **C. Simulation** | Length loss and branch match both within 10 points of the real ones | Either one more than 15 points off | Borderline |

- Small branches are under 2.5 mm wide in A and C, and under 2.0 mm in B.
- Repeatability is 1.96 x √2 x the within person standard deviation, as a percentage of the median.
- The alignment check has two parts. Large airways must sit within 1.5 mm (median) and 3.0 mm (90th percentile). Vessel forks near the lung edge must sit within 1.0 mm and 2.5 mm, measured the same way.
- The 5 mm slices are there for comparison only. They could never decide A.

## What came out

| | People | Result | Label |
| --- | --- | --- | --- |
| **A.** 2.5 mm instead of 1.25 mm slices | 23 | 26.2% of the length lost (middle half 21.0 to 28.7%, range 12.9 to 39.4%). 86.4% of small branches match | Sensitive |
| **A.** Soft instead of sharp filter | 8 | 2.45% difference (range 1.9 to 9.1%). 97.5% match | Inside the stable lines |
| **B.** Second scan | 22 | Repeatability 19.3%. 11 people pass the alignment check, and 90.1% of their small branches match | Inconclusive |
| **C.** Simulated 2.5 mm | 26 | 26.6% simulated, 26.3% real. Worst person 7.5 points off | Works |
| **C.** Simulated 5 mm | 26 | 73.9% simulated, 74.1% real. Worst person 7.8 points off | Works |

The protocol joins A and B into one outcome. Sensitive and inconclusive make the whole study **inconclusive**.

### How close the calls were

- **A is not close.** 22 of 23 people lost more than 15%. The label is the same with all 26 people, and without the three whose files I repaired.
- **B is close.** 19.3% sits just under the 20% line. Without the three repaired people it is 20.3%, and the label would have been unstable.
- **The alignment check decided B.** 17 of 22 people passed the airway part and 15 passed the vessel part, but only 11 passed both. In the 11 who failed, 87.7% of small branches still matched.

## Three changes, and why

Each one was written and hashed before the step it covers. No threshold moved.

1. **A new way to line up the scans.** It was set before I downloaded the other 23 people. The first method looked at the whole chest and followed the ribs instead of the lungs. None of the three pilot people passed. The new one looks at the lungs only: rigid, then affine, then Demons. I picked it on the pilot, so the verdict on B uses only the other 23 people. From here on each person had to pass the alignment check alone, and at least 15 had to pass.
2. **One grid for every scan.** This was set before the same download. nnU-Net fills in thick slices with nearest neighbour when the spacing is very uneven, so it would have treated thin and thick scans differently. On the pilot, the loss at 2.5 mm was 15.9, 29.8 and 23.9% on the shared grid, and 19.4, 28.2 and 22.4% the old way.
3. **A repair rule for odd files.** It was set before any model ran on the 23. In three people, 22 of 276 series held two passes or two slice thicknesses. The rule keeps the main pass. Every result is given with and without those three people.

## Found afterwards

The link between a deeper breath and more airway, and the idea of dividing by lung volume, came after the rules were locked. They are leads to test on new scans. They do not change any label.

## What this study cannot say

- **Whether the branches are real.** Turning up twice means consistent, not correct. Nobody traced these trees by hand.
- **Whether it holds elsewhere.** One hospital, one scanner maker, one model and 26 people with lung cancer.
- **That it was public in advance.** The lock lives in this repo's history, and the repo went public after the analysis. I had also measured five of these 26 people in an earlier pilot that I withdrew.
- **That the alignment is as good as it looks.** Where vessels are dense, the nearest fork can be the wrong one, and that hides errors.

## Words in the files

| In the files | In English |
| --- | --- |
| `KARARLI`, `KARARSIZ`, `SONUÇSUZ` | stable, unstable, inconclusive |
| `DUYARLI`, `ARA` | sensitive, in between |
| `ONGORUYOR`, `SINIRDA`, `ONGORMUYOR` | the simulation works, borderline, does not work |
| `durum`, `kayıp`, `ince`, `şans` | label, loss, small branches, chance |
| `B_temiz`, `B_nefes` | lung volumes within 15% of each other, or further apart |
| `alt sınır` | lower bound (people who failed the alignment check) |
| `pilot3`, `unseen23` | the three pilot people, the other 23 |
| `kernel` | the image filter: `LUNG` is sharp, `STANDARD` is soft |

## What the tests check

The tests run on Linux on every push. They check that the locked files still match their hashes, work out the results again from the tables, and try the measuring code on a made-up airway tree of known length. They also set up a fresh run folder and load every script in it. They do not download scans or run the models. That full run was done once, on one Mac mini.
