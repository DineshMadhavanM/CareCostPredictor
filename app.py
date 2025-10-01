import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils import load_model, predict_cost, get_risk_level, get_govt_vs_private_comparison, generate_pdf_report, estimate_accident_injury_cost, get_accident_cost_breakdown, get_government_scheme_recommendations
import os

# Page configuration
st.set_page_config(
    page_title="Medical Insurance Cost Predictor",
    page_icon="🏥",
    layout="wide"
)

# Initialize prediction history in session state
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []

# Initialize model and data
@st.cache_resource
def initialize_app():
    model_data = load_model()
    
    if os.path.exists('insurance_data.csv'):
        df = pd.read_csv('insurance_data.csv')
    else:
        from utils import generate_medical_dataset
        df = generate_medical_dataset()
        df.to_csv('insurance_data.csv', index=False)
    
    return model_data, df

model_data, df = initialize_app()

# Title and description
st.title("🏥 Medical Insurance Cost Predictor")
st.markdown("""
This application uses advanced Machine Learning (Random Forest and XGBoost) to predict medical insurance costs 
based on personal health and demographic factors. Explore how different factors affect insurance costs 
and compare government vs private insurance options.
""")

# Sidebar for model info
with st.sidebar:
    st.header("📊 Model Information")
    model_type = model_data.get('model_type', 'Random Forest')
    st.metric("Model Type", model_type)
    st.metric("Training Accuracy", f"{model_data['train_score']:.2%}")
    st.metric("Testing Accuracy", f"{model_data['test_score']:.2%}")
    st.metric("Dataset Size", f"{len(df):,} samples")
    
    if model_data.get('xgb_score') is not None:
        st.markdown("---")
        st.markdown("### 🏆 Model Comparison")
        st.write(f"**Random Forest:** {model_data['rf_score']:.2%}")
        st.write(f"**XGBoost:** {model_data['xgb_score']:.2%}")
        improvement = (model_data['xgb_score'] - model_data['rf_score']) * 100
        if improvement > 0:
            st.success(f"✅ XGBoost improved by {improvement:.1f}%")
        elif improvement < 0:
            st.info(f"ℹ️ Random Forest performed better by {abs(improvement):.1f}%")
        else:
            st.info("Both models performed equally")
    
    st.markdown("---")
    st.markdown("### 📈 Dataset Statistics")
    st.write(f"**Age Range:** {df['age'].min()} - {df['age'].max()} years")
    st.write(f"**BMI Range:** {df['bmi'].min():.1f} - {df['bmi'].max():.1f}")
    st.write(f"**Avg Cost:** ${df['charges'].mean():,.2f}")
    st.write(f"**Smokers:** {(df['smoker'] == 'yes').sum()} ({(df['smoker'] == 'yes').mean()*100:.1f}%)")
    
    st.markdown("---")
    st.markdown("### 📥 Export Data")
    st.metric("Predictions Made", len(st.session_state.prediction_history))
    
    if len(st.session_state.prediction_history) > 0:
        history_df = pd.DataFrame(st.session_state.prediction_history)
        csv_data = history_df.to_csv(index=False)
        
        st.download_button(
            label="📊 Download CSV",
            data=csv_data,
            file_name=f"insurance_predictions_history.csv",
            mime="text/csv",
            use_container_width=True
        )
        
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.prediction_history = []
            st.rerun()
    else:
        st.info("No predictions yet")

# Main content tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["🔮 Prediction", "📊 Visualizations", "🔄 What-If Analysis", "💰 Cost Comparison", "🚑 Accident/Injury Cost"])

# Tab 1: Prediction
with tab1:
    st.header("Insurance Cost Prediction")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Personal Information")
        age = st.slider("Age", min_value=18, max_value=64, value=30, help="Your current age in years")
        sex = st.selectbox("Gender", options=['male', 'female'])
        children = st.number_input("Number of Children", min_value=0, max_value=5, value=0, step=1)
        region = st.selectbox("Region", options=['northeast', 'northwest', 'southeast', 'southwest'])
    
    with col2:
        st.subheader("Health Information")
        bmi = st.slider("BMI (Body Mass Index)", min_value=15.0, max_value=50.0, value=25.0, step=0.1,
                       help="BMI = weight(kg) / height(m)²")
        smoker = st.selectbox("Smoking Status", options=['no', 'yes'])
        
        # BMI category display
        if bmi < 18.5:
            bmi_category = "Underweight"
        elif bmi < 25:
            bmi_category = "Normal weight"
        elif bmi < 30:
            bmi_category = "Overweight"
        else:
            bmi_category = "Obese"
        st.info(f"BMI Category: **{bmi_category}**")
    
    # Predict button
    if st.button("🔮 Predict Insurance Cost", type="primary", use_container_width=True):
        # Make prediction
        predicted_cost = predict_cost(model_data, age, sex, bmi, children, smoker, region)
        risk_level, risk_icon = get_risk_level(predicted_cost)
        
        # Save to prediction history
        from datetime import datetime
        prediction_record = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'age': age,
            'sex': sex,
            'bmi': bmi,
            'children': children,
            'smoker': smoker,
            'region': region,
            'predicted_cost': predicted_cost,
            'risk_level': risk_level,
            'monthly_premium': predicted_cost / 12
        }
        st.session_state.prediction_history.append(prediction_record)
        
        # Display results
        st.markdown("---")
        st.subheader("Prediction Results")
        
        result_col1, result_col2, result_col3 = st.columns(3)
        
        with result_col1:
            st.metric("Predicted Annual Cost", f"${predicted_cost:,.2f}")
        
        with result_col2:
            st.metric("Risk Level", f"{risk_icon} {risk_level}")
        
        with result_col3:
            monthly_cost = predicted_cost / 12
            st.metric("Monthly Premium (Est.)", f"${monthly_cost:,.2f}")
        
        # Cost breakdown
        st.markdown("---")
        st.subheader("Cost Factor Analysis")
        
        # Calculate impact of each factor
        base_prediction = predict_cost(model_data, 30, 'male', 25, 0, 'no', 'northeast')
        
        factor_impacts = {
            'Age Factor': ((age - 30) * 250),
            'BMI Factor': ((bmi - 25) * 200) if bmi > 25 else 0,
            'Smoking Factor': (predicted_cost * 0.6) if smoker == 'yes' else 0,
            'Children Factor': children * 500,
        }
        
        impact_df = pd.DataFrame({
            'Factor': factor_impacts.keys(),
            'Impact ($)': factor_impacts.values()
        })
        
        fig_impact = px.bar(impact_df, x='Factor', y='Impact ($)', 
                           title='Estimated Impact of Each Factor on Cost',
                           color='Impact ($)',
                           color_continuous_scale='RdYlGn_r')
        st.plotly_chart(fig_impact, use_container_width=True)
        
        # PDF Export
        st.markdown("---")
        st.subheader("Export Report")
        
        user_data = {
            'age': age,
            'sex': sex,
            'bmi': bmi,
            'children': children,
            'smoker': smoker,
            'region': region
        }
        comparison_data = get_govt_vs_private_comparison(predicted_cost)
        
        pdf_buffer = generate_pdf_report(user_data, predicted_cost, risk_level, comparison_data, factor_impacts)
        
        st.download_button(
            label="📄 Download PDF Report",
            data=pdf_buffer,
            file_name=f"insurance_prediction_report_{age}y_{sex}_{region}.pdf",
            mime="application/pdf",
            use_container_width=True
        )

# Tab 2: Visualizations
with tab2:
    st.header("Interactive Data Visualizations")
    
    viz_col1, viz_col2 = st.columns(2)
    
    with viz_col1:
        # Cost vs Age
        fig_age = px.scatter(df, x='age', y='charges', color='smoker',
                            title='Insurance Cost vs Age',
                            labels={'charges': 'Insurance Cost ($)', 'age': 'Age (years)'},
                            color_discrete_map={'yes': '#ff4444', 'no': '#44ff44'},
                            trendline='lowess')
        fig_age.update_layout(height=400)
        st.plotly_chart(fig_age, use_container_width=True)
        
        # Cost vs Children
        avg_by_children = df.groupby('children')['charges'].mean().reset_index()
        fig_children = px.bar(avg_by_children, x='children', y='charges',
                             title='Average Insurance Cost by Number of Children',
                             labels={'charges': 'Average Cost ($)', 'children': 'Number of Children'})
        fig_children.update_layout(height=400)
        st.plotly_chart(fig_children, use_container_width=True)
    
    with viz_col2:
        # Cost vs BMI
        fig_bmi = px.scatter(df, x='bmi', y='charges', color='smoker',
                            title='Insurance Cost vs BMI',
                            labels={'charges': 'Insurance Cost ($)', 'bmi': 'BMI'},
                            color_discrete_map={'yes': '#ff4444', 'no': '#44ff44'},
                            trendline='lowess')
        fig_bmi.update_layout(height=400)
        st.plotly_chart(fig_bmi, use_container_width=True)
        
        # Smoking Impact
        avg_by_smoker = df.groupby('smoker')['charges'].mean().reset_index()
        fig_smoker = px.bar(avg_by_smoker, x='smoker', y='charges',
                           title='Smoking Status Impact on Insurance Cost',
                           labels={'charges': 'Average Cost ($)', 'smoker': 'Smoker'},
                           color='smoker',
                           color_discrete_map={'yes': '#ff4444', 'no': '#44ff44'})
        fig_smoker.update_layout(height=400)
        st.plotly_chart(fig_smoker, use_container_width=True)
    
    # Regional analysis
    st.markdown("---")
    regional_stats = df.groupby('region')['charges'].agg(['mean', 'min', 'max']).reset_index()
    regional_stats.columns = ['Region', 'Average Cost', 'Minimum Cost', 'Maximum Cost']
    
    fig_region = go.Figure()
    fig_region.add_trace(go.Bar(name='Average', x=regional_stats['Region'], y=regional_stats['Average Cost']))
    fig_region.add_trace(go.Bar(name='Minimum', x=regional_stats['Region'], y=regional_stats['Minimum Cost']))
    fig_region.add_trace(go.Bar(name='Maximum', x=regional_stats['Region'], y=regional_stats['Maximum Cost']))
    fig_region.update_layout(title='Regional Cost Analysis', barmode='group', height=400)
    st.plotly_chart(fig_region, use_container_width=True)

# Tab 3: What-If Analysis
with tab3:
    st.header("What-If Analysis Tool")
    st.markdown("Adjust parameters below to see how changes affect your insurance cost prediction")
    
    # Store baseline values in session state
    if 'baseline_age' not in st.session_state:
        st.session_state.baseline_age = 30
        st.session_state.baseline_sex = 'male'
        st.session_state.baseline_bmi = 25.0
        st.session_state.baseline_children = 0
        st.session_state.baseline_smoker = 'no'
        st.session_state.baseline_region = 'northeast'
    
    baseline_col, whatif_col = st.columns(2)
    
    with baseline_col:
        st.subheader("📍 Baseline Scenario")
        base_age = st.slider("Baseline Age", 18, 64, st.session_state.baseline_age, key='base_age')
        base_sex = st.selectbox("Baseline Gender", ['male', 'female'], 
                               index=0 if st.session_state.baseline_sex == 'male' else 1, key='base_sex')
        base_bmi = st.slider("Baseline BMI", 15.0, 50.0, st.session_state.baseline_bmi, 0.1, key='base_bmi')
        base_children = st.number_input("Baseline Children", 0, 5, st.session_state.baseline_children, key='base_children')
        base_smoker = st.selectbox("Baseline Smoker", ['no', 'yes'],
                                  index=0 if st.session_state.baseline_smoker == 'no' else 1, key='base_smoker')
        base_region = st.selectbox("Baseline Region", ['northeast', 'northwest', 'southeast', 'southwest'],
                                  index=['northeast', 'northwest', 'southeast', 'southwest'].index(st.session_state.baseline_region),
                                  key='base_region')
        
        baseline_cost = predict_cost(model_data, base_age, base_sex, base_bmi, base_children, base_smoker, base_region)
        st.metric("Baseline Cost", f"${baseline_cost:,.2f}")
    
    with whatif_col:
        st.subheader("🔄 What-If Scenario")
        whatif_age = st.slider("What-If Age", 18, 64, base_age, key='whatif_age')
        whatif_sex = st.selectbox("What-If Gender", ['male', 'female'], 
                                 index=0 if base_sex == 'male' else 1, key='whatif_sex')
        whatif_bmi = st.slider("What-If BMI", 15.0, 50.0, base_bmi, 0.1, key='whatif_bmi')
        whatif_children = st.number_input("What-If Children", 0, 5, base_children, key='whatif_children')
        whatif_smoker = st.selectbox("What-If Smoker", ['no', 'yes'],
                                    index=0 if base_smoker == 'no' else 1, key='whatif_smoker')
        whatif_region = st.selectbox("What-If Region", ['northeast', 'northwest', 'southeast', 'southwest'],
                                    index=['northeast', 'northwest', 'southeast', 'southwest'].index(base_region),
                                    key='whatif_region')
        
        whatif_cost = predict_cost(model_data, whatif_age, whatif_sex, whatif_bmi, whatif_children, whatif_smoker, whatif_region)
        cost_difference = whatif_cost - baseline_cost
        percent_change = (cost_difference / baseline_cost) * 100 if baseline_cost > 0 else 0
        
        st.metric("What-If Cost", f"${whatif_cost:,.2f}", 
                 delta=f"${cost_difference:,.2f} ({percent_change:+.1f}%)")
    
    # Comparison visualization
    st.markdown("---")
    st.subheader("Scenario Comparison")
    
    comparison_data = pd.DataFrame({
        'Scenario': ['Baseline', 'What-If'],
        'Cost': [baseline_cost, whatif_cost]
    })
    
    fig_comparison = px.bar(comparison_data, x='Scenario', y='Cost',
                           title='Cost Comparison: Baseline vs What-If',
                           color='Scenario',
                           color_discrete_map={'Baseline': '#3498db', 'What-If': '#e74c3c'})
    fig_comparison.update_layout(height=400)
    st.plotly_chart(fig_comparison, use_container_width=True)
    
    # Parameter change summary
    st.subheader("Parameter Changes")
    changes = []
    if base_age != whatif_age:
        changes.append(f"Age: {base_age} → {whatif_age}")
    if base_sex != whatif_sex:
        changes.append(f"Gender: {base_sex} → {whatif_sex}")
    if base_bmi != whatif_bmi:
        changes.append(f"BMI: {base_bmi:.1f} → {whatif_bmi:.1f}")
    if base_children != whatif_children:
        changes.append(f"Children: {base_children} → {whatif_children}")
    if base_smoker != whatif_smoker:
        changes.append(f"Smoker: {base_smoker} → {whatif_smoker}")
    if base_region != whatif_region:
        changes.append(f"Region: {base_region} → {whatif_region}")
    
    if changes:
        for change in changes:
            st.write(f"• {change}")
    else:
        st.info("No parameters changed. Adjust values to see the impact.")

# Tab 4: Cost Comparison
with tab4:
    st.header("Government vs Private Insurance Comparison")
    st.markdown("""
    Compare estimated costs between government healthcare schemes and private insurance options.
    Government schemes typically provide basic coverage with lower premiums, while private insurance 
    offers comprehensive coverage with higher premiums.
    """)
    
    # Input section
    st.subheader("Enter Your Details")
    comp_col1, comp_col2 = st.columns(2)
    
    with comp_col1:
        comp_age = st.slider("Age", 18, 64, 35, key='comp_age')
        comp_sex = st.selectbox("Gender", ['male', 'female'], key='comp_sex')
        comp_bmi = st.slider("BMI", 15.0, 50.0, 27.0, 0.1, key='comp_bmi')
    
    with comp_col2:
        comp_children = st.number_input("Children", 0, 5, 1, key='comp_children')
        comp_smoker = st.selectbox("Smoker", ['no', 'yes'], key='comp_smoker')
        comp_region = st.selectbox("Region", ['northeast', 'northwest', 'southeast', 'southwest'], key='comp_region')
    
    if st.button("💰 Compare Insurance Options", type="primary", use_container_width=True):
        # Predict cost
        predicted_cost = predict_cost(model_data, comp_age, comp_sex, comp_bmi, comp_children, comp_smoker, comp_region)
        comparison = get_govt_vs_private_comparison(predicted_cost)
        risk_level_comp, _ = get_risk_level(predicted_cost)
        
        # Save to prediction history
        from datetime import datetime
        prediction_record = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'age': comp_age,
            'sex': comp_sex,
            'bmi': comp_bmi,
            'children': comp_children,
            'smoker': comp_smoker,
            'region': comp_region,
            'predicted_cost': predicted_cost,
            'risk_level': risk_level_comp,
            'monthly_premium': predicted_cost / 12
        }
        st.session_state.prediction_history.append(prediction_record)
        
        st.markdown("---")
        st.subheader("Cost Comparison Results")
        
        # Create comparison cards
        govt_col, private_col = st.columns(2)
        
        with govt_col:
            st.markdown("### 🏛️ Government Scheme")
            st.metric("Government Coverage", f"${comparison['govt_coverage']:,.2f}")
            st.metric("Your Out-of-Pocket", f"${comparison['govt_out_of_pocket']:,.2f}")
            st.metric("Coverage Percentage", f"{(comparison['govt_coverage']/predicted_cost)*100:.1f}%")
            
            st.markdown("**Pros:**")
            st.write("• Lower premiums")
            st.write("• Basic coverage included")
            st.write("• Government subsidized")
            
            st.markdown("**Cons:**")
            st.write("• Limited coverage")
            st.write("• Higher out-of-pocket costs")
            st.write("• Fewer hospital choices")
        
        with private_col:
            st.markdown("### 🏥 Private Insurance")
            st.metric("Base Plan Cost", f"${comparison['private_base']:,.2f}")
            st.metric("Premium Plan Cost", f"${comparison['private_premium']:,.2f}")
            avg_private = (comparison['private_base'] + comparison['private_premium']) / 2
            st.metric("Coverage Percentage", f"{(avg_private/predicted_cost)*100:.1f}%")
            
            st.markdown("**Pros:**")
            st.write("• Comprehensive coverage")
            st.write("• Wide hospital network")
            st.write("• Additional benefits")
            
            st.markdown("**Cons:**")
            st.write("• Higher premiums")
            st.write("• Complex terms")
            st.write("• Waiting periods")
        
        # Visual comparison
        st.markdown("---")
        st.subheader("Visual Cost Breakdown")
        
        comparison_df = pd.DataFrame({
            'Insurance Type': ['Government\nCoverage', 'Government\nOut-of-Pocket', 
                             'Private\nBase Plan', 'Private\nPremium Plan'],
            'Cost ($)': [comparison['govt_coverage'], comparison['govt_out_of_pocket'],
                        comparison['private_base'], comparison['private_premium']],
            'Category': ['Government', 'Government', 'Private', 'Private']
        })
        
        fig_comp = px.bar(comparison_df, x='Insurance Type', y='Cost ($)', 
                         color='Category',
                         title='Insurance Cost Comparison',
                         color_discrete_map={'Government': '#2ecc71', 'Private': '#3498db'})
        fig_comp.add_hline(y=predicted_cost, line_dash="dash", line_color="red",
                          annotation_text=f"Predicted Total Cost: ${predicted_cost:,.2f}")
        st.plotly_chart(fig_comp, use_container_width=True)
        
        # Recommendations
        st.markdown("---")
        st.subheader("💡 Recommendations")
        
        if comparison['govt_out_of_pocket'] < comparison['private_base']:
            st.success("✅ Government scheme may be more economical if you can manage the out-of-pocket costs.")
        else:
            st.info("ℹ️ Private insurance might offer better value with comprehensive coverage.")
        
        if comp_smoker == 'yes':
            st.warning("⚠️ As a smoker, consider quitting to significantly reduce insurance costs. Smoking can increase costs by 150-250%.")
        
        if comp_bmi > 30:
            st.warning("⚠️ High BMI increases insurance costs. Consider a weight management program to reduce premiums.")
        
        # Government Scheme Recommendations
        st.markdown("---")
        st.subheader("🏛️ Eligible Government Healthcare Schemes")
        st.markdown("Based on your profile, you may be eligible for the following government assistance programs:")
        
        recommendations = get_government_scheme_recommendations(
            comp_age, comp_children, comp_smoker, predicted_cost, comp_bmi, comp_region
        )
        
        for i, rec in enumerate(recommendations):
            with st.expander(f"{'🔴' if rec['priority'] == 'High' else '🟡'} {rec['name']} - {rec['priority']} Priority"):
                st.markdown(f"**Eligibility:** {rec['eligibility']}")
                st.markdown(f"**Coverage:** {rec['coverage']}")
                
                st.markdown("**Benefits:**")
                for benefit in rec['benefits']:
                    st.write(f"• {benefit}")
                
                st.markdown(f"**How to Apply:** {rec['application']}")
                
                if rec['priority'] == 'High':
                    st.success("✅ This program is highly recommended for your profile")
        
        if len(recommendations) > 0:
            st.info(f"💡 You qualify for {len(recommendations)} government healthcare programs. Consider applying to maximize your coverage and reduce out-of-pocket costs.")

# Tab 5: Accident/Injury Cost Estimation
with tab5:
    st.header("Accident/Injury Cost Estimation")
    st.markdown("""
    Estimate additional insurance costs for accidents or injuries. This helps you understand potential 
    out-of-pocket expenses and plan for unexpected medical events.
    """)
    
    # Personal info for context
    st.subheader("Your Profile")
    acc_col1, acc_col2 = st.columns(2)
    
    with acc_col1:
        acc_age = st.slider("Age", 18, 64, 35, key='acc_age')
        acc_sex = st.selectbox("Gender", ['male', 'female'], key='acc_sex')
        acc_bmi = st.slider("BMI", 15.0, 50.0, 27.0, 0.1, key='acc_bmi')
    
    with acc_col2:
        acc_children = st.number_input("Children", 0, 5, 1, key='acc_children')
        acc_smoker = st.selectbox("Smoker", ['no', 'yes'], key='acc_smoker')
        acc_region = st.selectbox("Region", ['northeast', 'northwest', 'southeast', 'southwest'], key='acc_region')
    
    # Accident/Injury Details
    st.markdown("---")
    st.subheader("Accident/Injury Details")
    
    accident_col1, accident_col2 = st.columns(2)
    
    with accident_col1:
        accident_type = st.selectbox(
            "Type of Accident/Injury",
            ['car accident', 'fall', 'sports injury', 'workplace injury', 'other'],
            help="Select the type of accident or injury"
        )
        
        severity = st.selectbox(
            "Severity Level",
            ['minor', 'moderate', 'severe', 'critical'],
            help="Minor: cuts, bruises | Moderate: sprains, minor fractures | Severe: major fractures, internal injuries | Critical: life-threatening"
        )
        
        recovery_days = st.slider(
            "Estimated Recovery Time (days)",
            min_value=1,
            max_value=365,
            value=30,
            help="Number of days needed for full recovery"
        )
    
    with accident_col2:
        hospitalization = st.selectbox(
            "Hospitalization Required?",
            ['no', 'yes'],
            help="Will you need to stay in the hospital?"
        )
        
        surgery = st.selectbox(
            "Surgery Required?",
            ['no', 'yes'],
            help="Will surgical intervention be necessary?"
        )
        
        st.metric("Recovery Period", f"{recovery_days} days" if recovery_days < 30 else f"{recovery_days//30} months")
    
    # Calculate button
    if st.button("💉 Estimate Accident/Injury Cost", type="primary", use_container_width=True):
        # Get base insurance cost
        base_cost = predict_cost(model_data, acc_age, acc_sex, acc_bmi, acc_children, acc_smoker, acc_region)
        
        # Get accident/injury cost
        accident_cost = estimate_accident_injury_cost(accident_type, severity, hospitalization, surgery, recovery_days)
        
        # Total cost
        total_cost = base_cost + accident_cost
        
        st.markdown("---")
        st.subheader("Cost Estimation Results")
        
        # Display metrics
        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        
        with metric_col1:
            st.metric("Base Annual Insurance", f"${base_cost:,.2f}")
        
        with metric_col2:
            st.metric("Accident/Injury Cost", f"${accident_cost:,.2f}")
        
        with metric_col3:
            st.metric("Total Cost", f"${total_cost:,.2f}")
        
        with metric_col4:
            increase_pct = (accident_cost / base_cost) * 100
            st.metric("Cost Increase", f"{increase_pct:.0f}%")
        
        # Cost breakdown
        st.markdown("---")
        st.subheader("Cost Breakdown")
        
        breakdown = get_accident_cost_breakdown(accident_type, severity, hospitalization, surgery, recovery_days)
        
        breakdown_df = pd.DataFrame({
            'Component': list(breakdown.keys()),
            'Cost ($)': list(breakdown.values())
        })
        
        fig_breakdown = px.bar(breakdown_df, x='Component', y='Cost ($)',
                              title='Detailed Cost Breakdown',
                              color='Cost ($)',
                              color_continuous_scale='Reds')
        fig_breakdown.update_layout(height=400)
        st.plotly_chart(fig_breakdown, use_container_width=True)
        
        # Financial Planning
        st.markdown("---")
        st.subheader("💰 Financial Planning")
        
        plan_col1, plan_col2 = st.columns(2)
        
        with plan_col1:
            st.markdown("### Immediate Costs")
            st.write(f"**Emergency Treatment:** ${breakdown.get('Base Treatment Cost', 0):,.2f}")
            if 'Hospitalization' in breakdown:
                st.write(f"**Hospital Stay:** ${breakdown['Hospitalization']:,.2f}")
            if 'Surgery' in breakdown:
                st.write(f"**Surgery:** ${breakdown['Surgery']:,.2f}")
        
        with plan_col2:
            st.markdown("### Ongoing Costs")
            if 'Daily Hospital Care' in breakdown:
                st.write(f"**Daily Care ({recovery_days} days):** ${breakdown['Daily Hospital Care']:,.2f}")
            st.write(f"**Recovery & Medication:** ${breakdown.get('Recovery & Medication', 0):,.2f}")
            st.write(f"**Monthly Average:** ${accident_cost/12:,.2f}")
        
        # Insurance Coverage Estimates
        st.markdown("---")
        st.subheader("📋 Insurance Coverage Estimates")
        
        govt_accident_coverage = min(accident_cost * 0.5, 10000)
        private_accident_coverage = accident_cost * 0.85
        
        coverage_col1, coverage_col2 = st.columns(2)
        
        with coverage_col1:
            st.markdown("### 🏛️ Government Insurance")
            st.metric("Estimated Coverage", f"${govt_accident_coverage:,.2f}")
            st.metric("Your Out-of-Pocket", f"${accident_cost - govt_accident_coverage:,.2f}")
            coverage_pct = (govt_accident_coverage / accident_cost) * 100
            st.metric("Coverage %", f"{coverage_pct:.1f}%")
        
        with coverage_col2:
            st.markdown("### 🏥 Private Insurance")
            st.metric("Estimated Coverage", f"${private_accident_coverage:,.2f}")
            st.metric("Your Out-of-Pocket", f"${accident_cost - private_accident_coverage:,.2f}")
            coverage_pct = (private_accident_coverage / accident_cost) * 100
            st.metric("Coverage %", f"{coverage_pct:.1f}%")
        
        # Recommendations
        st.markdown("---")
        st.subheader("💡 Recommendations")
        
        if severity in ['severe', 'critical']:
            st.error("⚠️ This is a serious medical event. Ensure you have comprehensive insurance coverage.")
        
        if accident_cost > 20000:
            st.warning("💰 High medical costs detected. Consider premium insurance plans for better protection.")
        
        if hospitalization == 'yes' and surgery == 'yes':
            st.info("🏥 Complex treatment requires both hospitalization and surgery. Private insurance may provide better coverage.")
        
        if accident_type == 'car accident':
            st.info("🚗 Car accident victims may be eligible for additional compensation through auto insurance claims.")
        
        if accident_type == 'workplace injury':
            st.info("👷 Workplace injuries may be covered under worker's compensation. Check with your employer.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p><strong>Medical Insurance Cost Predictor</strong> | Built with Streamlit & Machine Learning</p>
    <p>This tool provides estimates based on statistical models. Actual insurance costs may vary.</p>
</div>
""", unsafe_allow_html=True)
