from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import traceback

# --- 1. Import Core AI Modules ---
from modules.predict import predict_text
from modules.explain_gradients import explain_gradients
from modules.explain_attention import attention_scores

try:
    from modules.verifier import verify_news_context, analyze_search_results
    VERIFIER_AVAILABLE = True
except ImportError:
    print("[Warning] 'modules.verifier' not found. Live checking disabled.")
    VERIFIER_AVAILABLE = False

try:
    from modules.reliability import get_domain_reputation
    FORENSICS_AVAILABLE = True
except ImportError:
    print("[Warning] 'modules.reliability' not found. Domain forensics disabled.")
    FORENSICS_AVAILABLE = False

# --- 3. Optional Modules (Database/LIME) ---
try:
    from modules.explain_lime import explain_text
except ImportError:
    explain_text = None

try:
    from database.history_ops import save_prediction
except ImportError:
    save_prediction = None


app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

@app.route("/", methods=["GET"])
def home():
    try:
        return render_template("index.html")
    except Exception:
        return jsonify({
            "status": "Online", 
            "system": "Fake News Verification Engine",
            "modules": {
                "verifier": VERIFIER_AVAILABLE,
                "forensics": FORENSICS_AVAILABLE
            }
        })

@app.route("/predict", methods=["POST"])
def predict_api():
    """
    Main Business Endpoint.
    Returns: AI Prediction + Domain Forensics + Live Fact Check
    """
    try:
        data = request.get_json(force=True)
        
        # Inputs
        text = data.get("text", "")
        url = data.get("url", "") 
        
        if not text and not url:
            return jsonify({"error": "Provide 'text' or 'url' in JSON body"}), 400

        # --- LAYER 1: AI Prediction (DistilBERT) ---
        ai_result = predict_text(text) if text else {"prediction": "Unknown", "confidence": 0.0}

        # --- LAYER 2: Domain Forensics ---
        forensics_report = None
        if FORENSICS_AVAILABLE and url:
            try:
                forensics_report = get_domain_reputation(url)
            except Exception as e:
                print(f"[Forensics Error] {e}")
                forensics_report = {"score": 0.5, "flag": "Error", "details": "Forensics module failed"}
        
        # --- LAYER 3: Live Verification ---
        run_live_check = data.get("verify", True) 
        live_check_report = None
        
        if VERIFIER_AVAILABLE and run_live_check and text:
            try:
                search_hits = verify_news_context(text)
                analysis = analyze_search_results(search_hits)
                live_check_report = {
                    "analysis": analysis,
                    "sources": search_hits 
                }
            except Exception as e:
                print(f"[Verifier Warning] Live check failed: {e}")
                live_check_report = {
                    "analysis": "Live verification unavailable (External API Error).",
                    "sources": []
                }
        else:
             live_check_report = {
                "analysis": "Live verification disabled.",
                "sources": []
            }

        # --- LOGIC LAYER: CALCULATE FINAL VERDICT (The "Judge") ---
        # We override the raw AI score with a weighted multi-modal score.
        
        final_score = 0.0
        
        # 1. AI Score (Weight: 40%)
        # Convert "Fake" prediction to 0.0 and "Real" to 1.0
        ai_conf = float(ai_result.get('confidence', 0))
        ai_label = ai_result.get('prediction', '').lower()
        is_ai_fake = "fake" in ai_label or "label_0" in ai_label # Adjust based on your model's label map
        
        # If AI says Fake with 99% confidence, score is 0.01. If Real 99%, score is 0.99.
        ai_score_val = (1.0 - ai_conf) if is_ai_fake else ai_conf
        final_score += (ai_score_val * 0.4)
        
        # 2. Forensics Score (Weight: 30%)
        # Default to 0.5 (Neutral) if no URL provided
        forensics_val = float(forensics_report.get('score', 0.5)) if forensics_report else 0.5
        final_score += (forensics_val * 0.3)
        
        # 3. Live Check Score (Weight: 30%)
        # If we found live matching news sources, that's a huge green flag (1.0)
        # If we found nothing, it's neutral/suspicious (0.2)
        live_val = 0.2
        if live_check_report and len(live_check_report.get('sources', [])) > 0:
            live_val = 1.0
        final_score += (live_val * 0.3)

        # --- CIRCUIT BREAKER (The Fix) ---
        # If Domain is Untrusted (<=0.5) AND No Live Proof found (<=0.2), 
        # we SLASH the score by 50%. This forces the "Real" AI verdict to crash.
        if forensics_val <= 0.5 and live_val <= 0.2:
            print("[Logic] Triggering Safety Override: High Risk Signal")
            final_score = final_score * 0.5

        # --- DETERMINE FINAL LABEL ---
        # > 0.65 = Likely Real
        # 0.40 - 0.65 = Unverified / Uncertain
        # < 0.40 = Likely Fake
        
        final_label = "Real News"
        if final_score < 0.45:
            final_label = "Fake News"
        elif final_score < 0.70:
            final_label = "Unverified Source" # Frontend might still show this as green if not careful
            # Force it to 'Potential Fake' to trigger yellow/red if needed, 
            # or rely on score being low enough now due to multiplier.
        
        # UPDATE the response object to reflect this smart calculation
        # We replace the raw AI verdict with our calculated verdict
        ai_result['prediction'] = final_label
        # For confidence, we show how sure we are of the *Final Verdict*
        if final_label == "Fake News":
            ai_result['confidence'] = 1.0 - final_score
        else:
            ai_result['confidence'] = final_score

        # --- DATABASE LOGGING ---
        try:
            if save_prediction is not None:
                save_prediction({
                    "text": text,
                    "url": url,
                    "ai_prediction": ai_result, # Now contains the smart verdict
                    "forensics": forensics_report
                })
        except Exception:
            pass 

        # --- CONSTRUCT RESPONSE ---
        response = {
            "ai_analysis": ai_result,          
            "domain_forensics": forensics_report, 
            "live_fact_check": live_check_report  
        }
        
        return jsonify(response)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# --- EXPLAINABILITY ENDPOINTS ---

@app.route("/explain", methods=["POST"])
def explain_api():
    """ LIME Explanation (Slow) """
    try:
        data = request.get_json(force=True)
        text = data.get("text", "")
        if not explain_text:
            return jsonify({"error": "LIME module not loaded"}), 501
            
        num_features = int(data.get("num_features", 10))
        num_samples = int(data.get("num_samples", 200))
        
        explanation = explain_text(text, num_features=num_features, num_samples=num_samples)
        return jsonify({"explanation": explanation})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/explain_gradients", methods=["POST"])
def explain_gradients_api():
    """ Gradient Saliency (Fast) """
    try:
        data = request.get_json(force=True)
        text = data.get("text", "")
        return jsonify(explain_gradients(text))
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/explain_attention", methods=["POST"])
def explain_attention_api():
    """ Attention Maps """
    try:
        data = request.get_json(force=True)
        text = data.get("text", "")
        return jsonify({"attention": attention_scores(text)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)