"""
main.py
AI-Augmented Extreme Value Theory: Neural Conditional Tail Risk Engine
"""

import warnings
warnings.filterwarnings("ignore")
import pandas as pd

import data_loader
import features as feat
import garch_baseline
import neural_vol_model as nvm
import var_models
import backtesting
import visualizer


def main():
    print("\n" + "="*60)
    print("  AI-AUGMENTED EXTREME VALUE THEORY")
    print("  Neural Conditional Tail Risk Engine")
    print("="*60 + "\n")

    print("-"*40); print("STEP 1: Data"); print("-"*40)
    train_df, test_df, full_df = data_loader.load_data()

    print("\n"+"-"*40); print("STEP 2: Feature Engineering"); print("-"*40)
    train_feat = feat.build_features(train_df)
    full_feat  = feat.build_features(full_df)
    feature_cols = feat.get_feature_columns(train_feat)
    print(f"[FEATURES] Using: {feature_cols}")

    print("\n"+"-"*40); print("STEP 3: GARCH(1,1) Baseline"); print("-"*40)
    garch_params = garch_baseline.fit_garch(train_df["return"])
    garch_var_full = garch_baseline.recursive_garch_forecast(
        garch_params, full_df["return"], train_df.index[-1])

    print("\n"+"-"*40); print("STEP 4: Neural Volatility Model"); print("-"*40)
    nn_model, scaler = nvm.train_neural_vol_model(train_feat, feature_cols)
    neural_var_full = nvm.predict_neural_variance(nn_model, scaler, full_feat, feature_cols)

    test_index = test_df.index.intersection(full_feat.index)

    print("\n"+"-"*40); print("STEP 5: Computing VaR Series"); print("-"*40)
    CONF = 0.99

    normal_var = var_models.normal_var_rolling(full_df["return"], test_index, confidence=CONF)

    static_var, _ = var_models.static_evt_var(train_df["return"], test_index, confidence=CONF)

    garch_train_var = garch_var_full.reindex(train_df.index)
    garch_cond_var, _ = var_models.conditional_evt_var(
        train_df["return"], garch_train_var, garch_var_full, test_index, confidence=CONF)

    neural_train_var = neural_var_full.reindex(train_feat.index)
    neural_cond_var, _ = var_models.conditional_evt_var(
        train_df["return"].reindex(train_feat.index), neural_train_var,
        neural_var_full, test_index, confidence=CONF)

    var_dict = {"Normal": normal_var, "Static EVT": static_var,
                "GARCH-EVT": garch_cond_var, "Neural-EVT": neural_cond_var}

    print("\n"+"-"*40); print("STEP 6: Backtesting"); print("-"*40)
    test_returns = full_df["return"].reindex(test_index)

    results = []
    for name, var_series in var_dict.items():
        res = backtesting.full_backtest(test_returns, var_series.dropna(), CONF, name)
        results.append(res)

    results_df = pd.DataFrame(results)
    results_df.to_csv("output/backtest_results.csv", index=False)
    print(f"\n[OUTPUT] Saved output/backtest_results.csv")
    print("\n" + results_df[["model","n_violations","violation_rate","expected_rate",
                             "p_value_uc","indep_p_value_ind","cc_p_value_cc"]].to_string(index=False))

    print("\n"+"-"*40); print("STEP 7: Charts"); print("-"*40)
    visualizer.plot_var_overlay(test_returns, var_dict)
    visualizer.plot_volatility_comparison(
        (garch_var_full.reindex(test_index))**0.5,
        (neural_var_full.reindex(test_index))**0.5,
        full_df["return"].rolling(21).std().reindex(test_index))
    visualizer.plot_backtest_summary(results_df)

    print("\n" + "="*60)
    print("  ANALYSIS COMPLETE — see /output for charts and results CSV")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()