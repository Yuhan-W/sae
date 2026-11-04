# Post-hoc phase diagnostic

Recorded after primary runs and before the diagnostic. At p=.01 and equal importance, only 6/10 random starts reached the operational Shared category; the others retained one feature. This does not match a uniformly recovered sparse optimum.

The explicit feasible candidate W=[1,-1], b=0 has exact weighted MSE p^2(1+r)/12: errors occur only on co-occurrence, and E[min(U,V)^2]=1/6 for independent uniforms. The best one-feature candidate predicts the omitted mean and has MSE min(1,r)*(p/3-p^2/4)/2. At p=.01,r=1 these are approximately 0.00001667 and 0.00165417 respectively. Thus a one-feature solution cannot be globally optimal there. These are candidate losses, not the exact optimized phase boundary.

Run ten independent training-data streams from the explicitly antipodal initialization W=[1,-1], b=0 at this diagnostic condition, using the same optimizer settings and 10,000-step budget as the primary experiment. Evaluate each on fresh test inputs. This is a targeted post-hoc initialization check, not an independent unbiased replication and not a replacement for any random-start seed. Save all outcomes. Do not claim that success isolates a unique mechanism such as dead ReLU gradients without directly checking that mechanism.
