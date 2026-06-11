import os
import glob
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_NUM_INTEROP_THREADS'] = '2'
os.environ['TF_NUM_INTRAOP_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'

import re
import random
import pickle
import string
import hashlib
import requests
import numpy as np
import tensorflow as tf
from rapidfuzz.distance import Levenshtein
from zxcvbn import zxcvbn as zxcvbn_check
from scipy import sparse
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__, static_folder=".")
CORS(app)

vectorizer = None
tfidf_matrix = None
password_corpus = []

cnn_interpreter = None
lstm_interpreter = None
ppsm_interpreter = None
char_to_idx = None

def preload_data():
    global vectorizer, tfidf_matrix, password_corpus
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, 'password_ai')
    
    with open(os.path.join(model_dir, 'vectorizer.pkl'), 'rb') as f:
        vectorizer = pickle.load(f)
        
    tfidf_matrix = sparse.load_npz(os.path.join(model_dir, 'tfidf_matrix.npz'))
    
    with open(os.path.join(model_dir, 'password_corpus.pkl'), 'rb') as f:
        password_corpus = pickle.load(f)

def preload_models():
    global cnn_interpreter, lstm_interpreter, ppsm_interpreter, char_to_idx
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, 'models')
    
    cnn_interpreter = tf.lite.Interpreter(model_path=os.path.join(models_dir, 'cnn_model.tflite'))
    cnn_interpreter.allocate_tensors()
    print("Loaded CNN model")
    
    flex_delegate = None
    if hasattr(tf, '__path__') and len(tf.__path__) > 0:
        tf_path = tf.__path__[0]
        dll_patterns = [
            os.path.join(tf_path, '**', '*flexdelegate*.dll'),
            os.path.join(tf_path, '**', '*flex_delegate*.dll'),
            os.path.join(tf_path, '**', '*tensorflowlite_flex*.dll')
        ]
        
        found_dll = None
        for pattern in dll_patterns:
            matches = glob.glob(pattern, recursive=True)
            if matches:
                found_dll = matches[0]
                break
                
        if found_dll:
            try:
                flex_delegate = tf.lite.experimental.load_delegate(found_dll)
                print(f"Loaded flex delegate from {found_dll}")
            except Exception as e:
                print(f"Error loading flex delegate: {e}")
        else:
            print("Warning: Flex delegate DLL not found. Falling back to default interpreter.")
    else:
        print("Warning: Could not determine tf.__path__[0]")

    if flex_delegate:
        lstm_interpreter = tf.lite.Interpreter(model_path=os.path.join(models_dir, 'lstm_model.tflite'), experimental_delegates=[flex_delegate])
    else:
        lstm_interpreter = tf.lite.Interpreter(model_path=os.path.join(models_dir, 'lstm_model.tflite'))
    lstm_interpreter.allocate_tensors()
    print("Loaded LSTM model")
    
    if flex_delegate:
        ppsm_interpreter = tf.lite.Interpreter(model_path=os.path.join(models_dir, 'ppsm_model.tflite'), experimental_delegates=[flex_delegate])
    else:
        ppsm_interpreter = tf.lite.Interpreter(model_path=os.path.join(models_dir, 'ppsm_model.tflite'))
    ppsm_interpreter.allocate_tensors()
    print("Loaded PPSM model")
    
    with open(os.path.join(models_dir, 'char_to_idx.pkl'), 'rb') as f:
        char_to_idx = pickle.load(f)
    print("Loaded char_to_idx dictionary")

# Run once before any requests are handled
with app.app_context():
    preload_data()
    preload_models()

def calc_strength(pwd, top_similarity_score=0.0):
    result = zxcvbn_check(pwd)
    score = round(result['score'] * 2.5, 1)
    
    # Try different dictionary keys as zxcvbn might return variations 
    crack_time = result.get('crack_times_display', {}).get('offline_slow_hashing_1e4_per_second', 'Unknown')
    
    return {
        "score": score,
        "crack_time": crack_time,
        "suggestions": result['feedback']['suggestions'],
        "warning": result['feedback']['warning']
    }

def analyze_character_weakness(pwd):
    weak_endings = ['123', '!', '1', '01', '00', '99', '69']
    weak_beginnings = ['password', 'admin', 'user', 'login']
    
    analysis = []
    pwd_lower = pwd.lower()
    
    for i, char in enumerate(pwd):
        is_weak = False
        char_lower = char.lower()
        
        # Check repeated chars
        if i > 0 and char == pwd[i-1]:
            is_weak = True
            
        else:
            # Check endings/beginnings context
            for ending in weak_endings:
                if pwd_lower.endswith(ending) and i >= len(pwd) - len(ending):
                    is_weak = True
            
            for start in weak_beginnings:
                if pwd_lower.startswith(start) and i < len(start):
                    is_weak = True
                    
        analysis.append({
            "char": char,
            "position": i,
            "is_weak": is_weak
        })
        
    return analysis

def normalize_password(pwd):
    pwd_norm = pwd.lower()
    subs = {'@':'a', '3':'e', '1':'i', '0':'o', '$':'s', '7':'t', '#':'h'}
    for k, v in subs.items():
        pwd_norm = pwd_norm.replace(k, v)
    return pwd_norm

def check_fuzzy_matches(pwd, top_matches):
    fuzzy_hits = []
    norm_pwd = normalize_password(pwd)
    
    for match in top_matches:
        match_pwd = match['password']
        norm_match = normalize_password(match_pwd)
        dist = Levenshtein.distance(norm_pwd, norm_match)
        
        if dist <= 2:
            fuzzy_hits.append({
                "matched_password": match_pwd,
                "edit_distance": dist,
                "warning_message": f"Only {dist} character change(s) away from a known leaked password"
            })
    return fuzzy_hits

def hash_password_sha256(pwd):
    return hashlib.sha256(pwd.encode('utf-8')).hexdigest()

def check_hibp(pwd):
    try:
        sha1_hash = hashlib.sha1(pwd.encode('utf-8')).hexdigest().upper()
        prefix = sha1_hash[:5]
        suffix = sha1_hash[5:]
        
        url = f"https://api.pwnedpasswords.com/range/{prefix}"
        response = requests.get(url, timeout=3)
        
        if response.status_code == 200:
            hashes = (line.split(':') for line in response.text.splitlines())
            for h, count in hashes:
                if h == suffix:
                    return {
                        "found": True,
                        "breach_count": int(count),
                        "message": f"Found in {int(count):,} known breaches"
                    }
                    
            return {
                "found": False,
                "breach_count": 0,
                "message": "Not found in any known breach database"
            }
        else:
             return {
                "found": None,
                "message": "HIBP check unavailable"
            }
    except Exception as e:
        return {
            "found": None,
            "message": "HIBP check unavailable"
        }

def encode_password(pwd):
    encoded = [char_to_idx.get(c, 0) for c in pwd]
    if len(encoded) < 32:
        encoded = encoded + [0] * (32 - len(encoded))
    else:
        encoded = encoded[:32]
    return np.array([encoded])

def run_tflite_inference(interpreter, encoded_input):
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    input_dtype = input_details[0]['dtype']
    interpreter.set_tensor(input_details[0]['index'], encoded_input.astype(input_dtype))
    
    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]['index']).flatten()

def predict_ai_strength(pwd):
    encoded_pwd = encode_password(pwd)
    
    cnn_pred = run_tflite_inference(cnn_interpreter, encoded_pwd)
    lstm_pred = run_tflite_inference(lstm_interpreter, encoded_pwd)
    ppsm_pred = run_tflite_inference(ppsm_interpreter, encoded_pwd)
    
    # Each prediction is an array of probabilities for classes 0 to 4
    cnn_class = np.argmax(cnn_pred)
    lstm_class = np.argmax(lstm_pred)
    ppsm_class = np.argmax(ppsm_pred)
    
    cnn_score = float(round(cnn_class * 2.5, 1))
    lstm_score = float(round(lstm_class * 2.5, 1))
    ppsm_score = float(round(ppsm_class * 2.5, 1))
    
    # Calculate ensemble probabilities
    ensemble_probs = (cnn_pred + lstm_pred + ppsm_pred) / 3.0
    ensemble_class = np.argmax(ensemble_probs)
    confidence = float(round(ensemble_probs[ensemble_class] * 100, 1))
    
    ai_score = float(round(ensemble_class * 2.5, 1))
    
    if ai_score <= 2.5:
        ai_label = "Very Weak"
    elif ai_score <= 5.0:
        ai_label = "Weak"
    elif ai_score <= 7.5:
        ai_label = "Fair"
    else:
        ai_label = "Strong"
        
    return {
        "ai_score": ai_score,
        "confidence": confidence,
        "cnn_score": cnn_score,
        "lstm_score": lstm_score,
        "ppsm_score": ppsm_score,
        "ai_label": ai_label,
        "debug_cnn_raw": [round(float(x), 3) for x in cnn_pred],
        "debug_lstm_raw": [round(float(x), 3) for x in lstm_pred],
        "debug_shape": list(encoded_pwd.shape)
    }

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "ready",
        "corpus_size": len(password_corpus)
    })

@app.route('/', methods=['GET'])
def index():
    return send_file('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    if not data or 'password' not in data:
        return jsonify({"error": "Missing password"}), 400
        
    user_password = data['password']
    clean_pwd = user_password.strip().lower()
    
    # 1. Transform & Similarity
    user_vector = vectorizer.transform([clean_pwd])
    similarities = cosine_similarity(user_vector, tfidf_matrix).flatten()
    
    # 2. Get Top 10
    top_indices = similarities.argsort()[-10:][::-1]
    
    top_matches = []
    strength_scores_per_match = []
    
    for idx in top_indices:
        sim_score = float(similarities[idx])
        match_pwd = password_corpus[idx]
        top_matches.append({
            "password": match_pwd,
            "similarity": round(sim_score, 4)
        })
        # Calculate strength score for each top match itself
        match_strength = calc_strength(match_pwd, sim_score)
        strength_scores_per_match.append(match_strength['score'])
        
    top_similarity_score = top_matches[0]['similarity'] if top_matches else 0.0
    
    # 3. Strength Score
    strength_dict = calc_strength(clean_pwd, top_similarity_score)
    strength_score = strength_dict['score']
    crack_time = strength_dict['crack_time']
    zxcvbn_suggestions = strength_dict['suggestions']
    zxcvbn_warning = strength_dict['warning']
    
    ai_prediction = predict_ai_strength(clean_pwd)
    character_analysis = analyze_character_weakness(user_password)
    fuzzy_hits = check_fuzzy_matches(user_password, top_matches)
    hibp_result = check_hibp(user_password)
    
    # 4. Risk Label
    if hibp_result.get("found"):
        risk_label = "Dangerous"
    elif top_similarity_score > 0.4:
        risk_label = "Dangerous"
    elif top_similarity_score >= 0.15:
        risk_label = "Moderate"
    else:
        risk_label = "Safe"
        
    # 5. Suggested V1
    v1_subs = {'a': ['@','4'], 'e': ['3'], 'i': ['1','!'], 'o': ['0'], 's': ['$','5'], 't': ['7'], 'l': ['1'], 'h': ['#']}
    v1_pwd = ""
    for c in user_password:
        low_c = c.lower()
        if low_c in v1_subs:
            v1_pwd += random.choice(v1_subs[low_c])
        else:
            v1_pwd += c
    v1_pwd = ''.join(c.upper() if random.random() < 0.3 and c.isalpha() else c for c in v1_pwd)
    if not any(c.isdigit() for c in v1_pwd):
        v1_pwd += str(random.randint(10, 99))
    if not any(c in "!@#$%&*?" for c in v1_pwd):
        v1_pwd += random.choice("!@#$%&*?")
    suggested_v1 = v1_pwd
    
    # 6. Suggested V2
    v2_subs = {'a':'@', 'e':'3', 'i':'1', 'o':'0', 's':'$', 't':'7', 'l':'1', 'h':'#'}
    weak_patterns = ['123', 'password', 'qwerty', 'admin', 'letmein', 'login']
    
    best_v2 = ""
    best_v2_score = -1.0
    
    for attempt in range(10):
        v2_pwd = user_password
        for pattern in weak_patterns:
            v2_pwd = re.sub(pattern, '', v2_pwd, flags=re.IGNORECASE)
            
        if not v2_pwd: # Edge case: user typed "password" and it got removed completely
            v2_pwd = "P" + "".join(random.choices(string.ascii_letters, k=8))
            
        new_v2 = ""
        for c in v2_pwd:
            low_c = c.lower()
            if low_c in v2_subs:
                new_v2 += v2_subs[low_c]
            else:
                new_v2 += c
        v2_pwd = new_v2
        
        if not any(c.isdigit() for c in v2_pwd):
            v2_pwd += str(random.randint(10, 99))
            
        if not v2_pwd.startswith('#'):
            v2_pwd = '#' + v2_pwd
        if not v2_pwd.endswith('#'):
            v2_pwd = v2_pwd + '#'

        # Add 3 random characters in the middle to make it unique
        chars = string.ascii_letters + string.digits + "!@#$%&*?"
        random_str = ''.join(random.choices(chars, k=3))
        # Insert random string in the middle of the password
        mid = len(v2_pwd) // 2
        v2_pwd = v2_pwd[:mid] + random_str + v2_pwd[mid:]

        score_v2_dict = calc_strength(v2_pwd, 0.0)
        score_v2 = score_v2_dict['score']
        
        if score_v2 > best_v2_score:
            best_v2_score = score_v2
            best_v2 = v2_pwd
            
        if score_v2 >= 7.5:
            break
            
    suggested_v2 = best_v2
    v2_final_score = best_v2_score

    # 7. Logging
    safe_log_hash = hash_password_sha256(user_password)[:8] + '...'
    log_entry = f"Input: {safe_log_hash} | Similar: {top_matches[0]['password'] if top_matches else 'N/A'} | Similarity: {top_similarity_score:.2f} | Strength: {strength_score}/10 | V1: {suggested_v1} | V2: {suggested_v2}"
    
    try:
        log_file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'password_risk_report.txt')
        with open(log_file_path, 'a', encoding='utf-8') as f:
            f.write("=== New Password Check ===\n")
            for i, match in enumerate(top_matches):
                f.write(f"Input: {safe_log_hash} | Similar: {match['password']} | Similarity: {match['similarity']:.4f} | Score: {strength_scores_per_match[i]}/10\n")
            f.write(f"Suggested V1: {suggested_v1}\n")
            f.write(f"Suggested V2: {suggested_v2} (Score: {v2_final_score}/10)\n\n")
    except Exception as e:
        print(f"Failed to log: {e}")
            
    return jsonify({
        "top_matches": top_matches,
        "strength_score": strength_score,
        "crack_time": crack_time,
        "zxcvbn_suggestions": zxcvbn_suggestions,
        "zxcvbn_warning": zxcvbn_warning,
        "risk_label": risk_label,
        "suggested_v1": suggested_v1,
        "suggested_v2": suggested_v2,
        "v2_score": v2_final_score,
        "strength_scores_per_match": strength_scores_per_match,
        "ai_prediction": ai_prediction,
        "character_analysis": character_analysis,
        "fuzzy_hits": fuzzy_hits,
        "hibp_result": hibp_result,
        "log_entry": log_entry
    })

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000)
