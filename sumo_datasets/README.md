<!--
 * @Author: WANG Maonan
 * @Date: 2023-02-24 21:52:52
 * @Description: Diverse single-intersection test dataset
 * @LastEditTime: 2023-02-25 21:29:43
-->
# Road Network Overview

This folder contains diverse single-intersection road networks for running single-intersection traffic signal control experiments.
The networks vary along the following dimensions:

- Intersection structure
  - Lane counts, e.g. (3,3,3,3) and (4,4,4,4), or (3,4,3,4) and (3,3,4,4)
  - Topology (four-way intersection, T-intersection)
- Phase structure
  - Phase ordering, e.g. `phase 1` being north-south through vs. east-west through
  - Phase composition (count), e.g. the same intersection with two-phase, four-phase, or six-phase plans

Note: Each road network corresponds to 5 randomly generated traffic route files, for both training and testing.


## Training Networks

Contains 10 single-intersection variants in total:

- `train_four_3`
  - Four-way intersection, lane counts (3,3,3,3)
  - Two-phase, four-phase, four-phase (swapped order)
- `train_four_345`
  - Four-way intersection, lane counts (3,4,5,5)
  - Four-phase, four-phase (swapped order), six-phase
- `train_three_3`
  - Three-way intersection, lane counts (3,3,3)
  - Three-phase, three-phase (swapped order)
- `train_three_34`
  - Three-way intersection, lane counts (3,4,4)
  - Three-phase, three-phase (swapped order)


## Test Networks

The test set includes 5 networks: 3 synthetic test networks and 2 real-world networks.

- `test_four_3`
  - Four-way intersection, lane counts (3,3,3,3)
  - Six-phase
  - Compared to `train_four_3`, evaluates an unseen phase combination (six-phase)
- `test_four_34`
  - Four-way intersection, lane counts (3,3,4,4)
  - Four-phase
  - Compared to `train_four_3` and `train_four_345`, changes intersection structure while keeping phase structure
- `test_three_34`
  - Three-way intersection, lane counts (3,3,4)
  - Three-phase
  - Compared to `train_three_3` and `train_three_34`, changes intersection structure
- `cologne1`
  - Four-way intersection, lane counts (2,2,2,2)
  - Four-phase + overlapping phase
- `ingolstadt1`
  - Three-way intersection, lane counts (2,2,3)
  - Three-phase
