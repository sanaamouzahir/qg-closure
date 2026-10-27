**Figure training/nn1/training_nn1.png**

Step 1: ML predictor correction, net = learned starting iterate. Training loss and validation loss against the optimiser step (logarithmic loss axis). Loss = mean log(rho^2 + 1e-30), rho = |s(g-y)w| / |s y w|; training target = (u* - u_R)/s. Population: training loss = the logged running value at each evaluation step over the training samples; validation loss = the loss over the validation split at that step. Best validation loss 8.254224352893376 at step 7600; 7813 steps run.
