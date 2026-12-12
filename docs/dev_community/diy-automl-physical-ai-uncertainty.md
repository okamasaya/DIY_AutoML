---
title: "When a lower trajectory RMSE hides a worse estimate"
published: false
description: "Delayed observations, archive disagreement, and uncertainty-aware constraints in two public trajectory case studies."
tags: python, robotics, timeseries, datascience
series: "DIY AutoML Development Notes"
ai_disclosure_level: some_ai
---

Using five-second-old measurements at arrival cut the 3D position RMSE in half in a replay of a deep-sea vehicle's ascent. The depth error nearly tripled, and the nominal 95% position ellipsoid covered the reference position only 10% of the time.

That result came from a development check for DIY AutoML. I wanted to know what the position estimate, its uncertainty, and a downstream energy calculation could tell me when the input came from a public trajectory archive. I used two cases: NOAA's Deep Discoverer and JAXA's first Hayabusa mission.

## A delayed observation can help one axis and hurt another

NOAA publishes a one-second navigation track for dive EX2502 DIVE05. For one eight-minute ascent, I replayed the track and deliberately delayed groups of observations by five seconds. I compared accepting only on-time observations with using older observations when they arrived and no newer observation was available. The table covers the 100 timestamps in the delay windows. Coverage is the fraction of reference positions inside the nominal 95% position ellipsoid. NOAA's processed track serves as the reference for this replay. [Dive archive](https://www.ncei.noaa.gov/waf/okeanos-rov-cruises/ex2502/) · [How NOAA prepares the navigation track](https://repository.library.noaa.gov/view/noaa/70281/noaa_70281_DS1.pdf#page=44)

| Update policy | Depth RMSE | Horizontal RMSE | 3D RMSE | 95% ellipsoid coverage |
| --- | ---: | ---: | ---: | ---: |
| Update with on-time observations | 0.78 m | 8.37 m | 8.41 m | 73% |
| Use stale observations at their arrival time | 2.17 m | 3.48 m | 4.10 m | 10% |

The decrease in horizontal error outweighed the increase in depth error. Coverage also changed sharply. Reporting error by axis and checking the uncertainty region made both effects visible. The timestamps come from one continuous dive, so the coverage figures describe this replay.

I also compared straight, constant-speed segments with the recorded path for 229 minutes of descent and ascent, matching endpoints and elapsed time. The modeled energy equivalents of drag were 2.701 and 2.716 kWh. Changing the interval used to calculate speed from 30 to 240 seconds produced relative differences between 0.24% and 7.49%. The result is sensitive to how the velocities are estimated and to the drag model. [Deep Discoverer specifications](https://oceanexplorer.noaa.gov/wp-content/uploads/2026/04/rovs-factsheet-2023.pdf)

With current, drag, and efficiency varied across 4,000 scenarios, the 95th percentile for the recorded path was 4.99 kWh. That is 0.99 kWh above a hypothetical 4.0 kWh budget. The percentile is conditional on the scenario assumptions.

## Hayabusa's two position products tell a larger story

For a 36-minute rehearsal descent toward Itokawa in November 2005, I estimated a 3D trajectory and compared it with a coast reference that matched the start and end positions, velocities, and elapsed time. The external-force model included Itokawa's gravity and solar radiation pressure. With the NASA SPK as input, the estimated path stayed within about 0.10 m of its fitted reference. The positions from NASA's SPK and JAXA's optimized LIDAR product differed by a median of 5.14 m. The two products share some source observations. [NASA SPICE archive](https://pds.nasa.gov/ds-view/pds/viewProfile.jsp?dsid=HAY-A-SPICE-6-V1.0) · [JAXA LIDAR archive](https://darts.isas.jaxa.jp/en/datasets/hay-a-lidar-3-haylidar-v2.0)

![Hayabusa's 36-minute descent. The left panel shows distance to Itokawa's center. The right shows the NASA SPK estimate within 0.10 m of the coast reference and the JAXA LIDAR estimate about 5 m away.](https://raw.githubusercontent.com/okamasaya/DIY_AutoML/036023a262d393ed608c217284328a440943eae9/images/diy-automl/hayabusa-reconstruction-comparison.png)

*The two curves on the right use the same coast reference, fitted to the NASA SPK estimate.*

The modeled correction corresponded to about 0.060 g of propellant for the SPK reconstruction and 0.137 g for the LIDAR reconstruction. Within each reconstruction, the recorded-path estimate and its coast reference gave almost the same result. These are mass equivalents derived from modeled velocity changes. Measuring tank consumption would require time-aligned thruster and attitude logs. [Hayabusa propulsion specifications](https://electricrocket.org/IEPC/010.pdf)

In 2,000 scenarios based on the SPK reconstruction, the fifth percentile of closest distance to Itokawa's center was 1,310 m. An illustrative center-distance limit of 1,250 m gives about 60 m of margin in that calculation. A surface-clearance assessment would also require Itokawa's shape and orientation, as well as uncertainty in the source trajectory.

## Give an approximate constraint its own uncertainty

The development source now includes three Python functions. `add_quantization_covariance` adds the variance associated with independent uniform rounding. `fit_linear_constraints` fits measured quantities to linear constraints and takes an optional covariance for uncertain constraints. `propagate_covariance` carries the joint covariance to quantities such as displacement. The nonlinear case uses a first-order approximation through a supplied Jacobian. [JCGM guidance on measurement models](https://www.bipm.org/documents/20126/2071204/JCGM_GUM_6_2020.pdf)

Here is a small synthetic example from the development source. The inputs are two positions and a measured velocity, with a two-second interval. A 4 cm standard uncertainty allows the displacement to depart from the constant-velocity relation.

```python
import numpy as np
import uc_automail as uc_al

observations = [10.02, 10.49, 0.22]
base_cov = [[0.0004, 0.00024, 0], [0.00024, 0.0004, 0], [0, 0, 0.000225]]
cov = uc_al.add_quantization_covariance(base_cov, resolution=[0.01, 0.01, 0.005])
fit = uc_al.fit_linear_constraints(
    observations, cov, [[-1, 1, -2]], [0.0], constraint_covariance=[[0.04**2]],
)
displacement_sd = np.sqrt(uc_al.propagate_covariance([[-1, 1, 0]], fit["covariance"])[0, 0])
print(fit["residual_before"], fit["residual_after"], displacement_sd)
```

In 4,000 synthetic cases with a 4 cm standard deviation of the true departure from constant velocity, the nominal 95% interval contained the true displacement in 95.4% of cases without a constraint, 89.9% with an exact constraint, and 95.3% with the corresponding uncertain constraint. The exact constraint produced the smallest reported standard uncertainty. Checking coverage against known truth showed what happened to that narrower estimate.

## What to test next

1. **Start with simulated planar motion, then a short KITTI sequence.** Vary rounding and delay across straight driving, turning, and stops. Measure detection and false-alarm rates at known changes in displacement and heading. [KITTI raw data](https://www.cvlibs.net/datasets/kitti/raw_data.php)
2. **Test atmospheric variation with weather balloons.** Use time-stamped displacement and altitude for short-horizon forecasts under different wind conditions. [NOAA high-resolution radiosonde data](https://www.ncei.noaa.gov/metadata/geoportal/rest/metadata/item/gov.noaa.ncdc:C01630/html)
3. **Check near-Earth orbits and a separate one-dimensional series.** Use ISS predictions and Swarm precise orbit products for different reference conditions. For a scalar forecasting comparison, start with adjusted daily returns for Kioxia (285A) and a zero-return baseline. [NASA ISS trajectory data](https://www.nasa.gov/spot-the-station/) · [Swarm precise orbits](https://swarm-disc.github.io/product-catalogue-tools/SW_SP3xCOM_2_.html) · [J-Quants data specification](https://jpx-jquants.com/ja/spec/data-spec)

The next implementation work is to handle cross-time covariance and nonlinear constraints, then compare derived quantities under shared disturbances. The input identifiers, settings, results, and reproduction instructions are recorded in `experiments/deep_discoverer` and `experiments/hayabusa_itokawa`. The full manuscript and 4,000-case reproduction are in `docs/papers/DIY_AutoML_Physical_AI_20261129`. [Project repository](https://github.com/okamasaya/DIY_AutoML)

## Takeaways

Trajectory estimates carry the limits of their observations and reference tracks. When a fit uses an approximate constraint, record its uncertainty and check the coverage of the derived quantity alongside the residual and reported interval width.

This English draft was prepared with AI assistance from the experiment records.
