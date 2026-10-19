# Adaptive (constant-tolerance) runs — cost at achieved error (plots_adapt.py)

Log-log interpolation of the work-precision curve at the achieved error; the ratio is C(ARK3)/C(SANAA-5-ML) and C(ROS3P)/C(SANAA-5-ML).

| setting | scheme | C@1e-3 | C@1e-6 | C@1e-8 |
|---|---|---|---|---|
| heater128 | SANAA-5-ML (order 5) | 1,174 | 2,758 | 4,507 |
| heater128 | SANAA-ML (order 4) | 1,032 | 2,677 | 7,709 |
| heater128 | ARK3 | 1,035 | 3,013 | 14,237 |
| heater128 | ROS3P | 1,515 | 15,419 | 71,845 |
| heater128 | *speed-up of SANAA-5-ML* | 1e-03: ARK3 0.88×, ROS3P 1.3× | 1e-06: ARK3 1.1×, ROS3P 5.6× | 1e-08: ARK3 3.2×, ROS3P 16× |
| hotspot128 | SANAA-5-ML (order 5) | 2,210 | 2,346 | 5,743 |
| hotspot128 | SANAA-ML (order 4) | 1,232 | 2,750 | 5,754 |
| hotspot128 | ARK3 | 391 | 6,026 | 27,853 |
| hotspot128 | ROS3P | 648 | 12,960 | 60,426 |
| hotspot128 | *speed-up of SANAA-5-ML* | 1e-03: ARK3 0.18×, ROS3P 0.29× | 1e-06: ARK3 2.6×, ROS3P 5.5× | 1e-08: ARK3 4.8×, ROS3P 11× |
| S1 | SANAA-5-ML (order 5) | 1,778 | 4,329 | 6,932 |
| S1 | SANAA-ML (order 4) | 1,492 | 4,244 | 11,702 |
| S1 | ARK3 | 2,921 | 11,523 | 56,396 |
| S1 | ROS3P | 1,515 | 13,092 | 59,185 |
| S1 | *speed-up of SANAA-5-ML* | 1e-03: ARK3 1.6×, ROS3P 0.85× | 1e-06: ARK3 2.7×, ROS3P 3× | 1e-08: ARK3 8.1×, ROS3P 8.5× |
| S2 | SANAA-5-ML (order 5) | 1,096 | 1,702 | 3,394 |
| S2 | SANAA-ML (order 4) | 895 | 2,090 | 4,053 |
| S2 | ARK3 | 2,162 | 4,094 | 19,688 |
| S2 | ROS3P | 541 | 5,085 | 23,533 |
| S2 | *speed-up of SANAA-5-ML* | 1e-03: ARK3 2×, ROS3P 0.49× | 1e-06: ARK3 2.4×, ROS3P 3× | 1e-08: ARK3 5.8×, ROS3P 6.9× |
| S3 | SANAA-5-ML (order 5) | 2,834 | 4,880 | 10,118 |
| S3 | SANAA-ML (order 4) | 2,581 | 4,699 | 10,091 |
| S3 | ARK3 | 736 | 4,899 | 49,910 |
| S3 | ROS3P | 1,296 | 24,624 | 115,452 |
| S3 | *speed-up of SANAA-5-ML* | 1e-03: ARK3 0.26×, ROS3P 0.46× | 1e-06: ARK3 1×, ROS3P 5× | 1e-08: ARK3 4.9×, ROS3P 11× |
| S4 | SANAA-5-ML (order 5) | 1,115 | 1,874 | 3,245 |
| S4 | SANAA-ML (order 4) | 1,023 | 2,762 | 6,158 |
| S4 | ARK3 | 2,783 | 2,990 | 34,592 |
| S4 | ROS3P | 595 | 6,005 | 28,402 |
| S4 | *speed-up of SANAA-5-ML* | 1e-03: ARK3 2.5×, ROS3P 0.53× | 1e-06: ARK3 1.6×, ROS3P 3.2× | 1e-08: ARK3 11×, ROS3P 8.8× |
| burgers_smooth | SANAA-5-ML (order 5) | 1,441 | 2,146 | 3,568 |
| burgers_smooth | SANAA-ML (order 4) | 1,581 | 2,239 | 5,505 |
| burgers_smooth | ARK3 | 184 | 1,932 | 8,740 |
| burgers_smooth | ROS3P | 1,824 | 11,514 | 40,842 |
| burgers_smooth | *speed-up of SANAA-5-ML* | 1e-03: ARK3 0.13×, ROS3P 1.3× | 1e-06: ARK3 0.9×, ROS3P 5.4× | 1e-08: ARK3 2.4×, ROS3P 11× |
| burgers_steep | SANAA-5-ML (order 5) | 4,516 | 8,895 | 22,102 |
| burgers_steep | SANAA-ML (order 4) | 3,943 | 10,662 | 23,117 |
| burgers_steep | ARK3 | 1,035 | 12,512 | 55,361 |
| burgers_steep | ROS3P | 10,716 | 74,724 | 306,090 |
| burgers_steep | *speed-up of SANAA-5-ML* | 1e-03: ARK3 0.23×, ROS3P 2.4× | 1e-06: ARK3 1.4×, ROS3P 8.4× | 1e-08: ARK3 2.5×, ROS3P 14× |
| burgers_conv | SANAA-5-ML (order 5) | 3,915 | 3,915 | 5,978 |
| burgers_conv | SANAA-ML (order 4) | 3,972 | 3,972 | — |
| burgers_conv | ARK3 | 207 | 1,610 | 7,314 |
| burgers_conv | ROS3P | 4,224 | 17,418 | 59,154 |
| burgers_conv | *speed-up of SANAA-5-ML* | 1e-03: ARK3 0.053×, ROS3P 1.1× | 1e-06: ARK3 0.41×, ROS3P 4.4× | 1e-08: ARK3 1.2×, ROS3P 9.9× |