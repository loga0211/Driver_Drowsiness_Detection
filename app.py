import os
import json
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, ImageEnhance

# the 'dashboard' folder must sit next to this file
save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dashboard')
stage_names = ['Alert', 'Mild Fatigue', 'Severe Fatigue']
stage_of_class = {'Closed': 2, 'Open': 0, 'no_yawn': 0, 'yawn': 1}

st.set_page_config(page_title='Driver Drowsiness Detection', layout='wide')

@st.cache_resource
def load_model(name):
    return tf.keras.models.load_model(save_dir + '/' + name + '.keras')

with open(save_dir + '/results.json') as f:
    r = json.load(f)

classes = r['class_names']
comparison = pd.DataFrame(r['comparison']).set_index('Model')
models = list(comparison.index)

# ---------- Sidebar ----------
st.sidebar.header('Controls')
model_name = st.sidebar.selectbox('Model to explore', models, index=models.index('ResNet50'))
threshold = st.sidebar.slider('Flag predictions below this confidence (%)', 50, 99, 80)

st.title('Driver Drowsiness Detection')
tab1, tab2, tab3, tab4 = st.tabs(
    ['Overview', 'Compare Models', 'Fatigue Progression', 'Predict New Images'])

# ---------- Overview (follows the model chosen in the sidebar) ----------
with tab1:
    st.subheader(model_name)
    row = comparison.loc[model_name]
    best = comparison.loc['ResNet50']
    for col, metric in zip(st.columns(4), comparison.columns):
        difference = (row[metric] - best[metric]) * 100
        col.metric(metric, f"{row[metric]:.1%}",
                   None if model_name == 'ResNet50' else f"{difference:.1f} points vs ResNet50")

    left, right = st.columns(2)
    with left:
        as_percent = st.toggle('Show confusion matrix in %')
        matrix = np.array(r['matrices'][model_name], dtype=float)
        if as_percent:
            matrix = matrix / matrix.sum(axis=1, keepdims=True) * 100
        fig = px.imshow(matrix, x=classes, y=classes, color_continuous_scale='Blues',
                        text_auto='.1f' if as_percent else '.0f',
                        labels=dict(x='Predicted', y='Actual'))
        st.plotly_chart(fig)
    with right:
        curve = r['curves'][model_name]
        kind = st.radio('Training curve', ['accuracy', 'loss'], horizontal=True)
        data = pd.DataFrame({'Training': curve[kind], 'Validation': curve['val_' + kind]})
        data.index = data.index + 1
        fig = px.line(data, markers=True, labels=dict(index='Epoch', value=kind))
        st.plotly_chart(fig)

    split = st.radio('Images per class in', list(r['split_counts']), horizontal=True)
    counts = r['split_counts'][split]
    st.plotly_chart(px.bar(x=list(counts), y=list(counts.values()),
                           labels=dict(x='Class', y='Images')))

# ---------- Compare models ----------
with tab2:
    chosen = st.multiselect('Models', models, default=models)
    metric = st.selectbox('Metric', list(comparison.columns), index=1)
    if chosen:
        data = comparison.loc[chosen].sort_values(metric, ascending=False)
        fig = px.bar(data, x=data.index, y=metric, color=data.index, text_auto='.1%')
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(fig)
        st.dataframe(data.round(3))
    else:
        st.warning('Choose at least one model.')

# ---------- Fatigue ----------
with tab3:
    total = len(r['minute_stage'])
    minute = st.slider('Drive time (minutes)', 1, total, total)
    stage = r['minute_stage'][minute - 1]
    message = f"Minute {minute}: {stage_names[stage]}"
    if stage == 0:
        st.success(message)
    elif stage == 1:
        st.warning(message + ' - take a break soon')
    else:
        st.error(message + ' - STOP and rest')

    data = pd.DataFrame({'Level': r['minute_stage'][:minute],
                         'Average tiredness': r['minute_score'][:minute]},
                        index=range(1, minute + 1))
    fig = px.line(data, markers=True, labels=dict(index='Minute', value='Fatigue'))
    fig.update_yaxes(range=[-0.1, 2.1], tickvals=[0, 1, 2], ticktext=stage_names)
    fig.update_xaxes(range=[0.5, total + 0.5], dtick=1)
    st.plotly_chart(fig)
    st.caption('This drive was built from test images. It is not real driving video.')

# ---------- Predict new images (all models) ----------
with tab4:
    st.info('Use a clear face photo (yawn / no yawn) or a close-up of one eye (open / closed).')
    use = st.multiselect('Models to predict with', models, default=models)
    source = st.radio('Image source', ['Upload files', 'Use camera'], horizontal=True)
    if source == 'Upload files':
        files = st.file_uploader('Upload images', type=['jpg', 'jpeg', 'png'],
                                 accept_multiple_files=True)
    else:
        photo = st.camera_input('Take a photo')
        files = [photo] if photo else []

    brightness = st.slider('Brightness test (1.0 = original photo)', 0.2, 1.8, 1.0, 0.1)

    if files and use:
        summary = []    # one row per image, one column per model
        details = []    # one row per image and model
        for number, file in enumerate(files, start=1):
            picture = ImageOps.exif_transpose(Image.open(file)).convert('RGB')
            picture = ImageEnhance.Brightness(picture).enhance(brightness)
            small = picture.resize((224, 224), Image.NEAREST)
            x = np.array(small, dtype='float32')[None] / 255.0

            results = []
            chart = []
            summary_row = {'Image': file.name}
            for name in use:
                prob = load_model(name).predict(x, verbose=0)[0]
                label = classes[int(prob.argmax())]
                confidence = float(prob.max()) * 100
                results.append({'Model': name,
                                'Predicted Class': label,
                                'Confidence (%)': round(confidence, 1),
                                'Fatigue Level': stage_names[stage_of_class[label]],
                                'Check manually?': 'Yes' if confidence < threshold else 'No'})
                summary_row[name] = f"{label} ({confidence:.0f}%)"
                for c, p in zip(classes, prob):
                    chart.append({'Model': name, 'Class': c, 'Probability (%)': float(p) * 100})
            summary.append(summary_row)
            details += [{'Image': file.name, **row} for row in results]

            with st.expander(f"{number}. {file.name}", expanded=number <= 3):
                left, right = st.columns([1, 2])
                left.image(picture)
                right.dataframe(pd.DataFrame(results), hide_index=True)
                fig = px.bar(pd.DataFrame(chart), x='Class', y='Probability (%)',
                             color='Model', barmode='group')
                fig.update_yaxes(range=[0, 100])
                right.plotly_chart(fig, key=f'prob{number}')
                if len({row['Predicted Class'] for row in results}) > 1:
                    right.warning('The models disagree: check this image yourself.')

        st.subheader('All predictions')
        st.dataframe(pd.DataFrame(summary), hide_index=True)
        st.download_button('Download predictions (CSV)',
                           pd.DataFrame(details).to_csv(index=False),
                           'predictions.csv', 'text/csv')

    st.caption('Every model always picks one of the 4 classes, even for an unrelated picture.')
