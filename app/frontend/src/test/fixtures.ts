/**
 * Fixtures for the front-end tests.
 *
 * These mirror the real backend response shapes. The metric values are
 * **synthetic**: no row of any dataset, training or sealed test, appears here.
 * The score and threshold are invented numbers used to check that the UI
 * renders what the API returned — they are not model outputs.
 */
import type {
  ExplainabilityResponse,
  FinalResultsResponse,
  GlobalSelectionResponse,
  HealthResponse,
  ModelInfoResponse,
  PredictionResponse,
} from '../lib/api'
import { CANONICAL_ORDER, FALLBACK_DESCRIPTIONS, SYNTHETIC_EXAMPLE } from '../lib/features'

export const health: HealthResponse = {
  status: 'ok',
  model_family: 'random_forest',
  datasets_available: ['CM1', 'JM1', 'KC1', 'KC2', 'PC1'],
  models_loadable: true,
  n_features: 21,
}

export const modelInfo: ModelInfoResponse = {
  model_family: 'random_forest',
  decision: 15,
  phase: 11,
  feature_config: 'all_21_features',
  duplicate_policy: 'primary_all_rows',
  balancing: 'none',
  n_features: 21,
  features: CANONICAL_ORDER.map((name, position) => ({
    name,
    position,
    description: FALLBACK_DESCRIPTIONS[name] ?? '',
  })),
  datasets: [
    {
      dataset: 'CM1',
      threshold: 0.27816425825770086,
      threshold_policy: 'mcc_max',
      threshold_source: 'training_inner_oof',
      hyperparameters: { max_depth: 8, n_estimators: 300 },
      n_train: 404,
      n_defective_train: 38,
      model_artifact: 'CM1__random_forest__final.joblib',
    },
    {
      dataset: 'JM1',
      threshold: 0.3227625692839885,
      threshold_policy: 'mcc_max',
      threshold_source: 'training_inner_oof',
      hyperparameters: { max_depth: 16, n_estimators: 600 },
      n_train: 8708,
      n_defective_train: 1685,
      model_artifact: 'JM1__random_forest__final.joblib',
    },
  ],
  seed: 42,
  design_fingerprint: '18e2c9e4557b0c4873bb858d1a0f78d0a03307cce73c459a918e2780a72a529b',
}

/** An invented response, used only to assert the UI echoes the API. */
export const prediction: PredictionResponse = {
  dataset: 'CM1',
  model: 'random_forest',
  prediction: 1,
  label: 'Defective',
  score: 0.6123,
  threshold: 0.27816425825770086,
  metrics: Object.fromEntries(
    CANONICAL_ORDER.map((name) => [name, SYNTHETIC_EXAMPLE[name]]),
  ) as Record<string, number>,
}

export const finalResults: FinalResultsResponse = {
  evaluation: 'final_held_out_test',
  recomputed: false,
  model_family: 'random_forest',
  phase: 11,
  decision: 15,
  seed: 42,
  duplicate_policy: 'primary_all_rows',
  feature_config: 'all_21_features',
  balancing: 'none',
  design_fingerprint: '18e2c9e4557b0c4873bb858d1a0f78d0a03307cce73c459a918e2780a72a529b',
  datasets: [
    {
      dataset: 'CM1',
      model: 'random_forest',
      duplicate_policy: 'primary_all_rows',
      balancing: 'none',
      selected_config: { max_depth: 8, n_estimators: 300 },
      n_train: 404,
      n_test: 101,
      n_defective_train: 38,
      n_defective_test: 10,
      test_prevalence: 0.09900990099009901,
      threshold_policy: 'mcc_max',
      threshold_value: 0.27816425825770086,
      threshold_source: 'training_inner_oof',
      metrics: {
        average_precision: 0.23557015160667522,
        ap_baseline: 0.09900990099009901,
        ap_lift: 2.3792585312274195,
        pr_auc_trapezoid: 0.2007222528735792,
        roc_auc: 0.7769230769230769,
        precision: 0.125,
        recall: 0.1,
        f1: 0.1111111111111111,
        mcc: 0.025521848762736412,
        balanced_accuracy: 0.5115384615384616,
        specificity: 0.9230769230769231,
        accuracy: 0.8415841584158416,
      },
      confusion: { tn: 84, fp: 7, fn: 9, tp: 1 },
      operating_points: [
        {
          policy: 'mcc_max',
          threshold: 0.27816425825770086,
          positive_rate: 0.07920792079207921,
          mcc: 0.025521848762736412,
          f1: 0.1111111111111111,
          precision: 0.125,
          recall: 0.1,
          is_primary: true,
        },
      ],
    },
  ],
}

export const globalSelection: GlobalSelectionResponse = {
  selection_metric: 'pooled_oof_average_precision',
  selection_unit: 'global_model_family',
  selected_model_family: 'random_forest',
  hyperparameter_selection: 'frozen_phase7_inner_cv',
  outer_cv: 5,
  inner_cv: 5,
  n_tied_candidates: 1,
  tie_rule: 'earliest_in_canonical_order',
  pooled_observations: 12103,
  candidates: [
    {
      model: 'random_forest',
      duplicate_policy: 'primary_all_rows',
      balancing: 'none',
      pooled_average_precision: 0.4556325336340516,
      n_pooled_observations: 12103,
      pooled_prevalence: 0.1760720482524994,
      per_dataset: { CM1: { average_precision: 0.24833865096190622, n: 404 } },
      is_selected: true,
    },
    {
      model: 'svm',
      duplicate_policy: 'primary_all_rows',
      balancing: 'none',
      pooled_average_precision: 0.37083567713044047,
      n_pooled_observations: 12103,
      pooled_prevalence: 0.1760720482524994,
      per_dataset: { CM1: { average_precision: 0.17114875004768695, n: 404 } },
      is_selected: false,
    },
  ],
}

export const explainability: ExplainabilityResponse = {
  dataset: 'CM1',
  model: 'random_forest',
  duplicate_policy: 'primary_all_rows',
  n_rows_explained: 404,
  computed_on: 'training_partition',
  phase: 10,
  explainer: 'TreeExplainer',
  shap_version: '0.52.0',
  design_fingerprint: 'f6f8e3e2ca6f43bbae79e5ca95df82c7057d5b73174288c9023d28de02bbc808',
  seed: 42,
  test_evaluated: false,
  n_background: 100,
  features: [
    {
      name: 'uniq_Op',
      description: 'Number of unique operators',
      mean_abs_shap: 0.030230813200672065,
      mean_shap: -0.012312253075633406,
      rank: 1,
    },
    {
      name: 'lOComment',
      description: 'Halstead count of comment lines',
      mean_abs_shap: 0.026969843299042066,
      mean_shap: -0.002374991068368988,
      rank: 2,
    },
  ],
}
