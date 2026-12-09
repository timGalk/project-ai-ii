# E3 Baseline Results

Scored after E4 passed. These are baseline-only results; model comparison is E5.

Train-positive policy: **no train-positive NPIs are eligible in test**.

Peer z-score statistics are computed within the unlabeled 2024 test cohort. It uses no test labels; interpret it as a transductive unsupervised baseline.
Unscored peer-z rows are retained and ranked last. Ties use the pessimistic rule with ascending NPI identifiers.

## AUC and Recall@1% (95% stratified bootstrap CIs)

Intervals use 10,000 stratified bootstrap replicates, resampling positives and unlabelled providers separately; model scores are held fixed.

| label_set   | baseline                    | roc_auc | roc_auc_95%_CI | recall_at_1% | recall_at_1%_95%_CI |
| ----------- | --------------------------- | ------- | -------------- | ------------ | ------------------- |
| primary     | random_seed0                | 0.552   | [0.473, 0.631] | 0.000        | [0.000, 0.000]      |
| primary     | random_seed1                | 0.479   | [0.408, 0.552] | 0.000        | [0.000, 0.000]      |
| primary     | random_seed2                | 0.476   | [0.399, 0.553] | 0.000        | [0.000, 0.000]      |
| primary     | random_seed3                | 0.470   | [0.391, 0.552] | 0.020        | [0.000, 0.059]      |
| primary     | random_seed4                | 0.507   | [0.433, 0.578] | 0.020        | [0.000, 0.059]      |
| primary     | total_payment               | 0.537   | [0.451, 0.625] | 0.020        | [0.000, 0.059]      |
| primary     | peer_z_payment_by_specialty | 0.541   | [0.447, 0.634] | 0.020        | [0.000, 0.059]      |
| sensitivity | random_seed0                | 0.551   | [0.477, 0.623] | 0.000        | [0.000, 0.000]      |
| sensitivity | random_seed1                | 0.517   | [0.450, 0.584] | 0.000        | [0.000, 0.000]      |
| sensitivity | random_seed2                | 0.481   | [0.413, 0.551] | 0.000        | [0.000, 0.000]      |
| sensitivity | random_seed3                | 0.463   | [0.389, 0.537] | 0.017        | [0.000, 0.050]      |
| sensitivity | random_seed4                | 0.488   | [0.423, 0.554] | 0.017        | [0.000, 0.050]      |
| sensitivity | total_payment               | 0.522   | [0.442, 0.601] | 0.017        | [0.000, 0.050]      |
| sensitivity | peer_z_payment_by_specialty | 0.520   | [0.436, 0.604] | 0.017        | [0.000, 0.050]      |

A high lift from one hit is unstable. In particular, the primary total-payment result at K=1000 has one hit among 51 positives; do not cite its lift on its own.

## Hit-count and ranking metrics

| label_set   | baseline                    | k_label | k_requested | k_used | n       | n_positives | base_rate              | tp | precision              | recall               | lift                | k_covers_all |
| ----------- | --------------------------- | ------- | ----------- | ------ | ------- | ----------- | ---------------------- | -- | ---------------------- | -------------------- | ------------------- | ------------ |
| primary     | random_seed0                | 100     | 100.0       | 100    | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | random_seed0                | 500     | 500.0       | 500    | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | random_seed0                | 1000    | 1000.0      | 1000   | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | random_seed0                | 1%      | 0.01        | 12968  | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | random_seed0                | 5%      | 0.05        | 64837  | 1296723 | 51          | 3.9329910859913796e-05 | 4  | 6.169316902385983e-05  | 0.0784313725490196   | 1.5686068865907175  | False        |
| primary     | random_seed1                | 100     | 100.0       | 100    | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | random_seed1                | 500     | 500.0       | 500    | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | random_seed1                | 1000    | 1000.0      | 1000   | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | random_seed1                | 1%      | 0.01        | 12968  | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | random_seed1                | 5%      | 0.05        | 64837  | 1296723 | 51          | 3.9329910859913796e-05 | 2  | 3.0846584511929915e-05 | 0.0392156862745098   | 0.7843034432953587  | False        |
| primary     | random_seed2                | 100     | 100.0       | 100    | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | random_seed2                | 500     | 500.0       | 500    | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | random_seed2                | 1000    | 1000.0      | 1000   | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | random_seed2                | 1%      | 0.01        | 12968  | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | random_seed2                | 5%      | 0.05        | 64837  | 1296723 | 51          | 3.9329910859913796e-05 | 1  | 1.5423292255964957e-05 | 0.0196078431372549   | 0.39215172164767936 | False        |
| primary     | random_seed3                | 100     | 100.0       | 100    | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | random_seed3                | 500     | 500.0       | 500    | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | random_seed3                | 1000    | 1000.0      | 1000   | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | random_seed3                | 1%      | 0.01        | 12968  | 1296723 | 51          | 3.9329910859913796e-05 | 1  | 7.711289327575571e-05  | 0.0196078431372549   | 1.9606678883768192  | False        |
| primary     | random_seed3                | 5%      | 0.05        | 64837  | 1296723 | 51          | 3.9329910859913796e-05 | 1  | 1.5423292255964957e-05 | 0.0196078431372549   | 0.39215172164767936 | False        |
| primary     | random_seed4                | 100     | 100.0       | 100    | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | random_seed4                | 500     | 500.0       | 500    | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | random_seed4                | 1000    | 1000.0      | 1000   | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | random_seed4                | 1%      | 0.01        | 12968  | 1296723 | 51          | 3.9329910859913796e-05 | 1  | 7.711289327575571e-05  | 0.0196078431372549   | 1.9606678883768192  | False        |
| primary     | random_seed4                | 5%      | 0.05        | 64837  | 1296723 | 51          | 3.9329910859913796e-05 | 2  | 3.0846584511929915e-05 | 0.0392156862745098   | 0.7843034432953587  | False        |
| primary     | total_payment               | 100     | 100.0       | 100    | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | total_payment               | 500     | 500.0       | 500    | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | total_payment               | 1000    | 1000.0      | 1000   | 1296723 | 51          | 3.9329910859913796e-05 | 1  | 0.001                  | 0.0196078431372549   | 25.42594117647059   | False        |
| primary     | total_payment               | 1%      | 0.01        | 12968  | 1296723 | 51          | 3.9329910859913796e-05 | 1  | 7.711289327575571e-05  | 0.0196078431372549   | 1.9606678883768192  | False        |
| primary     | total_payment               | 5%      | 0.05        | 64837  | 1296723 | 51          | 3.9329910859913796e-05 | 6  | 9.253975353578974e-05  | 0.11764705882352941  | 2.3529103298860763  | False        |
| primary     | peer_z_payment_by_specialty | 100     | 100.0       | 100    | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | peer_z_payment_by_specialty | 500     | 500.0       | 500    | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | peer_z_payment_by_specialty | 1000    | 1000.0      | 1000   | 1296723 | 51          | 3.9329910859913796e-05 | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| primary     | peer_z_payment_by_specialty | 1%      | 0.01        | 12968  | 1296723 | 51          | 3.9329910859913796e-05 | 1  | 7.711289327575571e-05  | 0.0196078431372549   | 1.9606678883768192  | False        |
| primary     | peer_z_payment_by_specialty | 5%      | 0.05        | 64837  | 1296723 | 51          | 3.9329910859913796e-05 | 6  | 9.253975353578974e-05  | 0.11764705882352941  | 2.3529103298860763  | False        |
| sensitivity | random_seed0                | 100     | 100.0       | 100    | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | random_seed0                | 500     | 500.0       | 500    | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | random_seed0                | 1000    | 1000.0      | 1000   | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | random_seed0                | 1%      | 0.01        | 12968  | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | random_seed0                | 5%      | 0.05        | 64837  | 1296723 | 60          | 4.627048336460447e-05  | 4  | 6.169316902385983e-05  | 0.06666666666666667  | 1.33331585360211    | False        |
| sensitivity | random_seed1                | 100     | 100.0       | 100    | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | random_seed1                | 500     | 500.0       | 500    | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | random_seed1                | 1000    | 1000.0      | 1000   | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | random_seed1                | 1%      | 0.01        | 12968  | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | random_seed1                | 5%      | 0.05        | 64837  | 1296723 | 60          | 4.627048336460447e-05  | 2  | 3.0846584511929915e-05 | 0.03333333333333333  | 0.666657926801055   | False        |
| sensitivity | random_seed2                | 100     | 100.0       | 100    | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | random_seed2                | 500     | 500.0       | 500    | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | random_seed2                | 1000    | 1000.0      | 1000   | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | random_seed2                | 1%      | 0.01        | 12968  | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | random_seed2                | 5%      | 0.05        | 64837  | 1296723 | 60          | 4.627048336460447e-05  | 1  | 1.5423292255964957e-05 | 0.016666666666666666 | 0.3333289634005275  | False        |
| sensitivity | random_seed3                | 100     | 100.0       | 100    | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | random_seed3                | 500     | 500.0       | 500    | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | random_seed3                | 1000    | 1000.0      | 1000   | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | random_seed3                | 1%      | 0.01        | 12968  | 1296723 | 60          | 4.627048336460447e-05  | 1  | 7.711289327575571e-05  | 0.016666666666666666 | 1.666567705120296   | False        |
| sensitivity | random_seed3                | 5%      | 0.05        | 64837  | 1296723 | 60          | 4.627048336460447e-05  | 1  | 1.5423292255964957e-05 | 0.016666666666666666 | 0.3333289634005275  | False        |
| sensitivity | random_seed4                | 100     | 100.0       | 100    | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | random_seed4                | 500     | 500.0       | 500    | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | random_seed4                | 1000    | 1000.0      | 1000   | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | random_seed4                | 1%      | 0.01        | 12968  | 1296723 | 60          | 4.627048336460447e-05  | 1  | 7.711289327575571e-05  | 0.016666666666666666 | 1.666567705120296   | False        |
| sensitivity | random_seed4                | 5%      | 0.05        | 64837  | 1296723 | 60          | 4.627048336460447e-05  | 2  | 3.0846584511929915e-05 | 0.03333333333333333  | 0.666657926801055   | False        |
| sensitivity | total_payment               | 100     | 100.0       | 100    | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | total_payment               | 500     | 500.0       | 500    | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | total_payment               | 1000    | 1000.0      | 1000   | 1296723 | 60          | 4.627048336460447e-05  | 1  | 0.001                  | 0.016666666666666666 | 21.61205            | False        |
| sensitivity | total_payment               | 1%      | 0.01        | 12968  | 1296723 | 60          | 4.627048336460447e-05  | 1  | 7.711289327575571e-05  | 0.016666666666666666 | 1.666567705120296   | False        |
| sensitivity | total_payment               | 5%      | 0.05        | 64837  | 1296723 | 60          | 4.627048336460447e-05  | 6  | 9.253975353578974e-05  | 0.1                  | 1.9999737804031648  | False        |
| sensitivity | peer_z_payment_by_specialty | 100     | 100.0       | 100    | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | peer_z_payment_by_specialty | 500     | 500.0       | 500    | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | peer_z_payment_by_specialty | 1000    | 1000.0      | 1000   | 1296723 | 60          | 4.627048336460447e-05  | 0  | 0.0                    | 0.0                  | 0.0                 | False        |
| sensitivity | peer_z_payment_by_specialty | 1%      | 0.01        | 12968  | 1296723 | 60          | 4.627048336460447e-05  | 1  | 7.711289327575571e-05  | 0.016666666666666666 | 1.666567705120296   | False        |
| sensitivity | peer_z_payment_by_specialty | 5%      | 0.05        | 64837  | 1296723 | 60          | 4.627048336460447e-05  | 6  | 9.253975353578974e-05  | 0.1                  | 1.9999737804031648  | False        |
