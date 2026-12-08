**Figure training/nn2_inloop/training_nn2_inloop.png**

Step 2: ML increment correction, net = learned pass correction (in-loop round). Training loss and validation loss against the optimiser step (logarithmic loss axis). Loss = mean max(q,1e-2) sum_s ws_s E_s(s(net-y)) / den  (nn12.shell_energy, W-norm); training target = exact. Population: training loss = the logged running value at each evaluation step over the training samples; validation loss = the loss over the validation split at that step. Best validation loss 0.43420695694429534 at step 0; 1600 steps run.
