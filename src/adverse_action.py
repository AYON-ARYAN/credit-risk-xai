# # src/adverse_action.py. (for not rich interface )
# def generate_adverse_action(inst_df, top_n=3):
#     # inst_df: DataFrame with ['feature','shap_value','feature_value']
#     # pick top_n with positive shap (increase risk)
#     pos = inst_df[inst_df['shap_value']>0].sort_values('shap_value', ascending=False).head(top_n)
#     reasons = []
#     for _, row in pos.iterrows():
#         f = row['feature']
#         val = row['feature_value']
#         reasons.append(f"- {f.replace('_',' ').title()}: observed value {val} increased assessed risk.")
#     text = "We regret to inform you that your application was not approved. Reasons include:\n" + "\n".join(reasons) + "\nIf you believe this is incorrect, please contact support or provide additional documentation."
#     return text

# # usage
# # inst_df = explain_instance() # from explain.py
# # print(generate_adverse_action(inst_df))



# src/adverse_action.py
def generate_adverse_action(inst_df, top_n=3, threshold_text=None):
    """
    inst_df: DataFrame with feature, feature_value, shap_value sorted desc
    top_n: number of top positive contributors to mention
    threshold_text: optional string to include (e.g. probability threshold)
    """
    pos = inst_df[inst_df['shap_value']>0].sort_values('shap_value', ascending=False).head(top_n)
    if pos.empty:
        return "We regret to inform you that your application was not approved. No single dominant risk factor could be identified from the automated assessment. Please contact support to learn more."

    reasons = []
    for _, r in pos.iterrows():
        fname = r['feature'].replace('_',' ').title()
        val = r['feature_value']
        # human-friendly formatting
        if isinstance(val, float):
            val = round(val, 3)
        reasons.append(f"- {fname}: observed value {val} increased your assessed risk.")

    extra = ""
    if threshold_text:
        extra = f"\nNote: decisions are based on probability thresholds ({threshold_text})."

    text = (
        "We regret to inform you that your loan application was not approved based on the automated credit assessment. "
        "Primary factors affecting this decision include:\n"
        + "\n".join(reasons)
        + "\nIf you believe this decision is incorrect, you may provide additional documentation such as bank statements or proof of income. "
        "You may also request a manual review.\n"
        + extra
    )
    return text
