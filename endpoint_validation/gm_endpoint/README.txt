Scaled endpoint observable audit
================================
From the repository root:
  python3 run_updates.py quick --output-dir results/updates-quick
This also redraws the endpoint/cold figures and collects temperature_scales.pdf
in results/updates-quick/figures/ without changing reference files.
For just the GM audit (standard library; --plot additionally needs Matplotlib):
  python3 endpoint_validation/gm_endpoint/audit_gm_scaling.py --output-dir results/gm-audit
  python3 endpoint_validation/gm_endpoint/audit_gm_scaling.py --output-dir results/gm-audit --plot

This audit postprocesses the saved numerical exterior ODE solutions. It does
not rerun the ODEs or assume predicted endpoint exponents in the data.
The independent interior/exterior integrations and their convergence
checks remain in the parent validation directory. The inner entropy uses the
matched seed product. Fit windows, sample counts, source hashes, definitions
and limitations are recorded in gm_scaling_audit.json. This tests observables;
the metric convergence is derived analytically in the supplement.
