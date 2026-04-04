from flask import Flask, request, jsonify, render_template
import pandas as pd
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.pipeline import ChurnPipeline

app = Flask(__name__)
pipeline = ChurnPipeline()


# ── Pages ─────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict-page')
def predict_page():
    return render_template('predict.html')


@app.route('/batch-page')
def batch_page():
    return render_template('batch.html')


# ── REST API ──────────────────────────────────────────────────────────────────

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Single customer churn prediction.
    POST /api/predict
    Body (JSON):
    {
        "Age": 35, "Gender": "Male", "Tenure": 12,
        "MonthlyCharges": 70.0, "ContractType": "Month-to-Month",
        "TotalCharges": 840.0, "TechSupport": "No",
        "InternetService": "Fiber Optic"
    }
    """
    try:
        data = request.get_json(force=True)
        result = pipeline.predict_single(
            age=data['Age'],
            gender=data['Gender'],
            tenure=data['Tenure'],
            monthly_charges=data['MonthlyCharges'],
            contract_type=data['ContractType'],
            total_charges=data['TotalCharges'],
            tech_support=data['TechSupport'],
            internet_service=data['InternetService']
        )
        return jsonify({'status': 'success', 'data': result})
    except KeyError as e:
        return jsonify({'status': 'error', 'message': f'Missing field: {e}'}), 400
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/predict/batch', methods=['POST'])
def predict_batch():
    """
    Batch prediction from uploaded CSV file.
    POST /api/predict/batch
    Form-data: file=<csv file>
    """
    try:
        if 'file' not in request.files:
            return jsonify({'status': 'error', 'message': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'status': 'error', 'message': 'Empty filename'}), 400

        df = pd.read_csv(file)
        results_df = pipeline.predict(df)

        churn_count = (results_df['Churn_Prediction'] == 'Yes').sum()
        total       = len(results_df)

        records = results_df[['Churn_Prediction', 'Churn_Probability', 'Risk_Level']].to_dict(orient='records')

        return jsonify({
            'status':       'success',
            'total':        total,
            'churn_count':  int(churn_count),
            'churn_rate':   round(churn_count / total * 100, 2),
            'predictions':  records
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model': 'Random Forest', 'version': '1.0.0'})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
