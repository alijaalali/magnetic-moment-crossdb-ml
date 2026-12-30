#!/bin/bash
# Runs the full pipeline in order. Run from any directory; all paths are relative to this
# script's directory (override with MAGMOM_ROOT). Requires MP_API_KEY for step 1 only.
# Step 1 is skipped because data/mp_magmom_raw.json is shipped. The NEMAD tables are not
# shipped and must be downloaded separately (see README, 'Raw input files').
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
[ -f data/mp_magmom_raw.json ] || $PY build_mp_magmom_table.py
for s in phase1_pipeline subgroup_variance_controlled hubbard_u_feature \
         domain_adversarial_nn dann_feature_attribution domain_flag_baseline \
         targeted_finetuning finetuning_extended_scale finetuning_more_seeds \
         multimodel_panel multimodel_panel_extended nemad_ordering_validation \
         mp_jarvis_nemad_direct_comparison selective_prediction \
         20_extended_analysis_suite 21_build_extended_figures \
         make_figures 22_graphical_abstract_version1 22b_graphical_abstract_version2; do
  echo "== $s"
  $PY $s.py
done
