from flask import Flask, request, jsonify
import uuid
import time
import google.generativeai as genai
from openai import OpenAI
import json 
from datetime import datetime, timedelta
import random
import os
from dotenv import load_dotenv
import logging

load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- API Configs ---
genai.configure(api_key=os.environ.get('GEMINI_API_KEY'))
gemini_model = genai.GenerativeModel("models/gemini-1.5-flash-8b-latest")

groq = OpenAI(api_key=os.environ.get('GROQ_API_KEY'), base_url="https://api.groq.com/openai/v1")
openrouter = OpenAI(api_key=os.environ.get('OPENROUTER_API_KEY'), base_url="https://openrouter.ai/api/v1")

# --- App Setup ---
from flask_cors import CORS
app = Flask(__name__)
CORS(app)
sessions = {}

# --- Question Categories for Comprehensive Medical Assessment ---
QUESTION_CATEGORIES = [
    "chief_complaint",
    "symptoms_detail",
    "duration_progression",
    "aggravating_relieving_factors",
    "medical_history",
    "lifestyle_factors",
    "physical_examination",
    "systemic_symptoms",
    "psychological_impact",
    "previous_treatments"
]

# --- Helper Functions ---

def get_gemini_response(prompt, max_retries=2):
    for attempt in range(max_retries + 1):
        try:
            response = gemini_model.generate_content(prompt)
            if response and response.text:
                return response.text.strip()
            else:
                logger.warning(f"Gemini returned empty response on attempt {attempt + 1}")
        except Exception as e:
            logger.error(f"Gemini Error (attempt {attempt + 1}): {e}")
            if attempt < max_retries:
                time.sleep(2 ** attempt)  # Exponential backoff
    return "[Gemini Error] All attempts failed"

def get_groq_response(prompt, max_retries=2):
    for attempt in range(max_retries + 1):
        try:
            response = groq.chat.completions.create(
                model="llama3-8b-8192", 
                messages=[{"role": "user", "content": prompt}],
                timeout=30  # Add timeout
            )
            if response and response.choices and response.choices[0].message.content:
                return response.choices[0].message.content.strip()
            else:
                logger.warning(f"Groq returned empty response on attempt {attempt + 1}")
        except Exception as e:
            logger.error(f"Groq Error (attempt {attempt + 1}): {e}")
            if attempt < max_retries:
                time.sleep(2 ** attempt)
    return "[Groq Error] All attempts failed"

def get_openrouter_response(prompt, max_retries=2):
    for attempt in range(max_retries + 1):
        try:
            response = openrouter.chat.completions.create(
                model="openai/gpt-3.5-turbo", 
                messages=[{"role": "user", "content": prompt}],
                timeout=30  # Add timeout
            )
            if response and response.choices and response.choices[0].message.content:
                return response.choices[0].message.content.strip()
            else:
                logger.warning(f"OpenRouter returned empty response on attempt {attempt + 1}")
        except Exception as e:
            logger.error(f"OpenRouter Error (attempt {attempt + 1}): {e}")
            if attempt < max_retries:
                time.sleep(2 ** attempt)
    return "[OpenRouter Error] All attempts failed"

def vote_best_response(responses):
    # Filter out error responses
    valid_responses = [r for r in responses if not r.startswith("[") or "Error" not in r]
    if not valid_responses:
        return responses[0] if responses else "No response available"
    return max(set(valid_responses), key=valid_responses.count)

def get_next_question_category(session):
    """Determine which category of questions to ask next based on completeness and confidence"""
    asked_categories = session.get("asked_categories", [])
    
    # First, check if we have enough confidence to stop
    if session.get("confidence", 0) >= 0.8:  # 80% confidence threshold
        return None
    
    # Then check for unasked categories
    for category in QUESTION_CATEGORIES:
        if category not in asked_categories:
            return category
    
    # If all categories asked but still low confidence, prioritize follow-up in most relevant categories
    if session.get("confidence", 0) < 0.6:
        # Identify key categories based on initial answers
        if "chief_complaint" in session and "symptoms_detail" in session:
            return random.choice(["symptoms_detail", "physical_examination", "aggravating_relieving_factors"])
    
    return None

def assess_confidence_and_completeness(session):
    """Evaluate how confident we are in the diagnosis and if we have enough information"""
    if not session.get("chat_history"):
        session["confidence"] = 0
        return {"confidence": 0, "missing_info": [], "sufficient_for_diagnosis": False}
        
    history_text = "\n".join([f"Q: {x['question']}\nA: {x['answer']}" for x in session["chat_history"]])
    
    prompt = f"""Evaluate the following medical Q&A session and provide a confidence score (0-1) about whether we have enough information for a diagnosis.

User Summary: {session['summary']}
Q&A Session:
{history_text}

Consider:
1. Have we covered all relevant symptom details?
2. Do we understand the progression and duration?
3. Have we identified aggravating/relieving factors?
4. Is the medical history complete enough?
5. Are there any obvious gaps in information?

Respond ONLY with a JSON object containing:
{{
  "confidence": <0-1>,
  "missing_info": [<list of key missing information pieces>],
  "sufficient_for_diagnosis": <true/false>
}}"""

    try:
        responses = []
        
        gemini_response = get_gemini_response(prompt)
        if not gemini_response.startswith("[Gemini Error]"):
            responses.append(gemini_response)
        
        if responses:
            best_response = vote_best_response(responses)
            evaluation = json.loads(best_response)
            session["confidence"] = evaluation.get("confidence", 0)
            session["missing_info"] = evaluation.get("missing_info", [])
            return evaluation
    except Exception as e:
        logger.error(f"Error in confidence assessment: {e}")
    
    # Default values if parsing fails
    session["confidence"] = min(0.5, len(session["chat_history"]) / 10)  # Basic heuristic
    return {
        "confidence": session["confidence"],
        "missing_info": [],
        "sufficient_for_diagnosis": len(session["chat_history"]) >= 5
    }

def ask_detailed_question(user_summary, chat_history, category, session):
    """Ask comprehensive medical questions based on category"""
    history_text = "\n".join([f"Q: {x['question']}\nA: {x['answer']}" for x in chat_history]) if chat_history else "No previous questions"
    
    # If we have missing info from confidence assessment, prioritize those
    if session.get("missing_info"):
        missing_prompt = f"""Based on the medical Q&A session below, ask exactly ONE concise, clear multiple-choice question to clarify: {session['missing_info'][0]}

User Summary: {user_summary}
Previous Answers:
{history_text}

IMPORTANT FORMATTING RULES:
1. Your response must start immediately with "Question:" followed by the question text
2. After the question, include exactly 3 options labeled "Options:" followed by:
   1. <option 1>
   2. <option 2>
   3. <option 3>
3. Do NOT include any introductory text, explanations, or other content
4. Keep the question concise (1 sentence) and options brief (2-5 words each)

Example of required format:
Question: What time of day is your pain usually worst?
Options:
1. Morning
2. Afternoon
3. Evening

Now generate your question following these rules exactly:"""
        
        responses = []
        gemini_response = get_gemini_response(missing_prompt)
        if not gemini_response.startswith("[Gemini Error]"):
            responses.append(gemini_response)
            
        groq_response = get_groq_response(missing_prompt)
        if not groq_response.startswith("[Groq Error]"):
            responses.append(groq_response)
        
        if responses:
            return vote_best_response(responses)
    
    # Common format instructions for all categories
    format_instructions = """IMPORTANT FORMATTING RULES:
1. Your response must start immediately with "Question:" followed by the question text
2. After the question, include exactly 3 options labeled "Options:" followed by:
   1. <option 1>
   2. <option 2>
   3. <option 3>
3. Do NOT include any introductory text, explanations, or other content
4. Keep the question concise (1 sentence) and options brief (2-5 words each)

Example of required format:
Question: What time of day is your pain usually worst?
Options:
1. Morning
2. Afternoon
3. Evening

Now generate your question following these rules exactly:"""
    
    category_prompts = {
        "chief_complaint": f"""Ask a detailed question about the user's main complaint based on their initial summary: "{user_summary}"

Focus on getting specific details about what bothers them most. Ask about location, sensation, or appearance.

{format_instructions}""",

        "symptoms_detail": f"""Ask about specific symptoms the user is experiencing based on:
User summary: {user_summary}
Previous answers: {history_text}

Focus on visible signs, sensations, or changes they've noticed. Ask about one specific symptom at a time.

{format_instructions}""",

        "duration_progression": f"""Ask about when the problem started and how it has changed over time based on:
User summary: {user_summary}
Previous answers: {history_text}

Ask specifically about timeline, frequency, or progression patterns.

{format_instructions}""",

        "aggravating_relieving_factors": f"""Ask about what makes the condition better or worse based on:
User summary: {user_summary}
Previous answers: {history_text}

Focus on triggers, activities, or treatments that affect the symptoms.

{format_instructions}""",

        "medical_history": f"""Ask about relevant medical history based on:
User summary: {user_summary}
Previous answers: {history_text}

Focus on past conditions, surgeries, or family history that might be relevant.

{format_instructions}""",

        "lifestyle_factors": f"""Ask about lifestyle factors that might be relevant based on:
User summary: {user_summary}
Previous answers: {history_text}

Focus on diet, exercise, stress, sleep, or occupational factors.

{format_instructions}""",

        "physical_examination": f"""Ask about physical characteristics or examination findings based on:
User summary: {user_summary}
Previous answers: {history_text}

Focus on appearance, texture, temperature, or physical changes they can observe.

{format_instructions}""",

        "systemic_symptoms": f"""Ask about general body symptoms based on:
User summary: {user_summary}
Previous answers: {history_text}

Focus on fever, fatigue, weight changes, or other general symptoms.

{format_instructions}""",

        "psychological_impact": f"""Ask about how this condition affects their daily life or mood based on:
User summary: {user_summary}
Previous answers: {history_text}

Focus on emotional impact, social effects, or quality of life changes.

{format_instructions}""",

        "previous_treatments": f"""Ask about treatments they have tried based on:
User summary: {user_summary}
Previous answers: {history_text}

Focus on medications, remedies, or therapies they have used.

{format_instructions}"""
    }
    
    prompt = category_prompts.get(category, category_prompts["chief_complaint"])
    
    responses = []
    gemini_response = get_gemini_response(prompt)
    if not gemini_response.startswith("[Gemini Error]"):
        responses.append(gemini_response)
        
    groq_response = get_groq_response(prompt)
    if not groq_response.startswith("[Groq Error]"):
        responses.append(groq_response)
    
    # Additional validation step
    valid_responses = []
    for response in responses:
        # Basic check if response follows required format
        if response.startswith("Question:") and "Options:" in response:
            valid_responses.append(response)
    
    if valid_responses:
        return vote_best_response(valid_responses)
    else:
        # Fallback question if all responses fail format check
        return """Question: How would you describe the severity of your symptoms?
Options:
1. Mild
2. Moderate
3. Severe"""

def create_fallback_report(user_summary, chat_history):
    """Create a basic fallback report when AI models fail"""
    symptoms_list = [user_summary]
    if chat_history:
        symptoms_list.extend([qa.get("answer", "") for qa in chat_history[:3]])  # First 3 answers
    
    return json.dumps({
        "patient": {
            "id": f"PAT-{random.randint(100000, 999999)}",
            "name": "Patient Name",
            "age": "Not specified",
            "gender": "Not specified",
            "location": "Not specified",
            "dateOfReport": datetime.now().strftime('%A, %B %d, %Y at %I:%M %p IST'),
            "submittedBy": "AI Medical Assistant",
            "contactNumber": "Not provided",
            "emergencyContact": "Not provided",
            "occupation": "Not specified",
            "maritalStatus": "Not specified",
            "bloodGroup": "Unknown",
            "height": "Not specified",
            "weight": "Not specified",
            "bmi": "Not calculated",
            "allergies": ["None reported"],
            "currentMedications": ["None reported"],
            "familyHistory": ["No relevant family history reported"],
            "lifestyleFactors": {
                "smoking": False,
                "alcohol": "Not specified",
                "diet": "Not specified",
                "exercise": "Not specified",
                "sleepPattern": "Not specified",
                "stressLevel": "Not specified",
                "occupationHazards": []
            }
        },
        "consultation": {
            "chiefComplaint": user_summary,
            "duration": "Not specified",
            "onset": "Not specified",
            "progression": "Not specified",
            "severity": "Moderate",
            "impactOnDailyLife": "Not specified",
            "symptoms": symptoms_list,
            "aggravatingFactors": ["Not specified"],
            "relievingFactors": ["Not specified"],
            "previousTreatments": ["None reported"],
            "medicalHistory": ["Not specified"],
            "systemicSymptoms": {
                "fever": False,
                "fatigue": False,
                "weightLoss": False,
                "appetite": "Not specified",
                "sleep": "Not specified"
            },
            "psychologicalImpact": {
                "anxiety": False,
                "depression": False,
                "socialIsolation": False,
                "workImpact": "Not specified"
            }
        },
        "physicalFindings": {
            "affectedAreas": [
                {
                    "id": 1,
                    "bodyPart": "forehead",
                    "name": "Primary affected area",
                    "description": user_summary,
                    "severity": "Moderate",
                    "symptoms": [user_summary],
                    "images": [],
                    "distribution": "Localized",
                    "symmetry": "Unknown",
                    "borders": "Not specified",
                    "texture": "Not specified",
                    "tenderness": "Not specified",
                    "temperature": "Normal"
                }
            ],
            "otherFindings": "Limited information available",
            "vitalSigns": {
                "temperature": "98.6°F",
                "pulse": "72/min",
                "bloodPressure": "120/80 mmHg",
                "respiratoryRate": "16/min"
            },
            "generalExamination": {
                "consciousness": "Alert and oriented",
                "hydration": "Well hydrated",
                "nutrition": "Adequate",
                "lymphNodes": "Not examined",
                "joints": "Not examined"
            }
        },
        "assessment": {
            "likelyDiagnosis": "Requires professional medical evaluation for accurate diagnosis",
            "confidence": "Low - Limited information available",
            "differentialDiagnoses": [
                "Multiple conditions possible",
                "Professional examination required",
                "Further testing may be needed"
            ],
            "riskFactors": ["Not assessed"],
            "complications": ["Not assessed"],
            "urgency": "Non-urgent - Schedule routine consultation",
            "referralNeeded": True
        },
        "recommendations": [
            {
                "type": "professional",
                "text": "Schedule appointment with healthcare provider for proper diagnosis and examination",
                "priority": "Critical"
            },
            {
                "type": "monitoring",
                "text": "Monitor symptoms and note any changes or worsening",
                "priority": "High"
            },
            {
                "type": "emergency",
                "text": "Seek immediate medical attention if symptoms worsen significantly or new concerning symptoms develop",
                "priority": "High"
            },
            {
                "type": "followup",
                "text": "Follow up with healthcare provider within 1-2 weeks if symptoms persist",
                "priority": "Medium"
            }
        ],
        "diagnosticTests": {
            "recommended": ["Physical examination by healthcare provider"],
            "notRequired": ["Cannot determine without professional assessment"]
        },
        "treatmentPlan": {
            "immediate": ["Consult healthcare provider"],
            "longTerm": ["Follow professional medical advice"],
            "lifestyle": ["Maintain healthy lifestyle habits"]
        },
        "followUp": {
            "nextVisit": "1-2 weeks or as advised by healthcare provider",
            "emergencyCriteria": ["Severe worsening of symptoms", "Development of new concerning symptoms", "Signs of infection or complications"],
            "monitoring": ["Track symptom changes", "Note any new symptoms", "Monitor response to any treatments"]
        }
    })

def generate_comprehensive_medical_report(user_summary, chat_history):
    """Generate complete medical report data with better error handling"""
    history_text = "\n".join([f"Q: {x['question']}\nA: {x['answer']}" for x in chat_history]) if chat_history else "No additional questions answered"
    
    # Simplified prompt that's more likely to generate valid JSON
    prompt = f"""Generate a medical report in JSON format based on this patient information.

Patient Summary: {user_summary}

Questions and Answers:
{history_text}

Return ONLY a valid JSON object with this exact structure (fill in all fields based on available information):

{{
  "patient": {{
    "id": "PAT-{random.randint(100000, 999999)}",
    "name": "Patient Name",
    "age": "Not specified",
    "gender": "Not specified",
    "dateOfReport": "{datetime.now().strftime('%A, %B %d, %Y at %I:%M %p IST')}",
    "allergies": ["None reported"],
    "currentMedications": ["None reported"]
  }},
  "consultation": {{
    "chiefComplaint": "{user_summary}",
    "duration": "Not specified",
    "severity": "Moderate",
    "symptoms": ["{user_summary}"]
  }},
  "physicalFindings": {{
    "affectedAreas": [
      {{
        "id": 1,
        "bodyPart": "forehead",
        "name": "Primary concern",
        "description": "{user_summary}",
        "severity": "Moderate"
      }}
    ]
  }},
  "assessment": {{
    "likelyDiagnosis": "Professional medical evaluation recommended",
    "confidence": "Medium",
    "urgency": "Non-urgent"
  }},
  "recommendations": [
    {{
      "type": "professional",
      "text": "Consult with healthcare provider for proper diagnosis",
      "priority": "High"
    }}
  ]
}}

Important: Return ONLY the JSON object, no extra text or explanations."""

    # Try to get at least one successful response
    responses = []
    
    # Try Gemini first
    gemini_response = get_gemini_response(prompt)
    if not gemini_response.startswith("[Gemini Error]"):
        responses.append(gemini_response)
    
    # Try Groq
    groq_response = get_groq_response(prompt)
    if not groq_response.startswith("[Groq Error]"):
        responses.append(groq_response)
    
    # Try OpenRouter
    openrouter_response = get_openrouter_response(prompt)
    if not openrouter_response.startswith("[OpenRouter Error]"):
        responses.append(openrouter_response)
    
    # If no successful responses, create a fallback
    if not responses:
        logger.error("All AI models failed to generate response")
        return [create_fallback_report(user_summary, chat_history)]
    
    return responses

def parse_medical_json(response_text):
    """Enhanced JSON parsing with better error handling"""
    try:
        # Remove any markdown code blocks
        response_text = response_text.replace('```json', '').replace('```', '').strip()
        
        # Try to find JSON content
        start_idx = response_text.find('{')
        end_idx = response_text.rfind('}') + 1
        
        if start_idx != -1 and end_idx != -1:
            json_str = response_text[start_idx:end_idx]
            parsed = json.loads(json_str)
            
            # Basic validation - check if it has some expected structure
            if isinstance(parsed, dict) and len(parsed) > 0:
                return parsed
            else:
                logger.warning("JSON appears empty or invalid")
                return {"error": "Invalid JSON structure", "raw": response_text}
        else:
            logger.warning("No JSON found in response")
            return {"error": "No valid JSON found", "raw": response_text}
            
    except json.JSONDecodeError as e:
        logger.error(f"JSON parsing error: {str(e)}")
        return {"error": f"JSON parsing error: {str(e)}", "raw": response_text}
    except Exception as e:
        logger.error(f"Unexpected error in JSON parsing: {str(e)}")
        return {"error": f"Unexpected error: {str(e)}", "raw": response_text}

# --- API Routes ---

@app.route('/start', methods=['POST'])
def start_session():
    data = request.json
    summary = data.get('summary', '')
    session_id = str(uuid.uuid4())
    sessions[session_id] = {
        "summary": summary, 
        "chat_history": [], 
        "questions_asked": 0,
        "asked_categories": [],
        "confidence": 0,
        "missing_info": []
    }
    logger.info(f"Started new session {session_id} with summary: {summary[:100]}...")
    return jsonify({"session_id": session_id, "message": "Session started."})

@app.route('/question', methods=['GET'])
def get_question():
    session_id = request.args.get("session_id")
    session = sessions.get(session_id)
    if not session:
        return jsonify({"error": "Invalid session ID"}), 400
    
    # First assess our current confidence level
    assessment = assess_confidence_and_completeness(session)
    
    # Check if we have enough information
    if assessment.get("sufficient_for_diagnosis", False) or session["confidence"] >= 0.8:
        return jsonify({"message": "Sufficient information gathered. Fetch diagnosis instead."})

    # Get next question category
    category = get_next_question_category(session)
    if not category:
        return jsonify({"message": "All question categories completed. Fetch diagnosis."})

    question = ask_detailed_question(session["summary"], session["chat_history"], category, session)
    session["last_question"] = question
    session["last_category"] = category
    session["questions_asked"] += 1
    
    logger.info(f"Generated question for session {session_id}, category: {category}")
    
    return jsonify({
        "question": question,
        "category": category,
        "progress": {
            "current": session["questions_asked"],
            "confidence": session["confidence"],
            "completed_categories": session["asked_categories"],
            "missing_info": session.get("missing_info", [])
        }
    })

@app.route('/answer', methods=['POST'])
def submit_answer():
    data = request.json
    session_id = data.get("session_id")
    answer = data.get("answer")

    session = sessions.get(session_id)
    if not session or "last_question" not in session:
        return jsonify({"error": "Invalid session or missing question"}), 400

    # Extract question text
    question_text = session["last_question"].split("Question:")[1].split("Options:")[0].strip() if "Question:" in session["last_question"] else session["last_question"]
    
    session["chat_history"].append({"question": question_text, "answer": answer})
    
    # Mark category as completed if this was a category-based question
    if "last_category" in session:
        category = session["last_category"]
        if category not in session["asked_categories"]:
            session["asked_categories"].append(category)
        del session["last_category"]
    
    del session["last_question"]

    # Update confidence after new answer
    assess_confidence_and_completeness(session)

    logger.info(f"Recorded answer for session {session_id}: {answer[:50]}...")

    return jsonify({
        "message": "Answer recorded.",
        "progress": {
            "current": len(session["chat_history"]),
            "confidence": session["confidence"],
            "completed_categories": session["asked_categories"],
            "missing_info": session.get("missing_info", [])
        }
    })

@app.route('/diagnosis', methods=['GET'])
def get_diagnosis():
    session_id = request.args.get("session_id")
    session = sessions.get(session_id)
    if not session:
        return jsonify({"error": "Invalid session ID"}), 400

    logger.info(f"Generating diagnosis for session {session_id}")
    
    try:
        # Generate comprehensive medical report
        results = generate_comprehensive_medical_report(session["summary"], session["chat_history"])
        logger.info(f"Got {len(results)} responses from AI models")
        
        parsed_results = []
        for i, result in enumerate(results):
            logger.info(f"Parsing result {i+1}: {result[:100]}...")  # Log first 100 chars
            parsed = parse_medical_json(result)
            parsed_results.append(parsed)

        # Find the best valid result
        valid_results = [r for r in parsed_results if "error" not in r]
        
        if valid_results:
            final_report = valid_results[0]  # Use the first valid result
            logger.info("Successfully generated medical report")
            
            # Add session summary to the report
            complete_report = {
                "success": True,
                "report": final_report,
                "session_summary": {
                    "session_id": session_id,
                    "total_questions": len(session["chat_history"]),
                    "categories_covered": session["asked_categories"],
                    "final_confidence": session["confidence"],
                    "generated_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                }
            }
            
            # Try to save JSON file (but don't fail if it doesn't work in deployment)
            try:
                # Only try to save if running locally (check for specific local path)
                target_directory = r"C:\Users\omgos\OneDrive\Desktop\Om\HaskBois\test\public"
                if os.path.exists(os.path.dirname(target_directory)):
                    filename = "report.json"
                    file_path = os.path.join(target_directory, filename)
                    
                    os.makedirs(target_directory, exist_ok=True)
                    
                    with open(file_path, 'w', encoding='utf-8') as f:
                        json.dump(complete_report, f, indent=2, ensure_ascii=False)
                    
                    logger.info(f"Medical report saved to: {file_path}")
                
            except Exception as e:
                logger.warning(f"Could not save JSON file (this is normal in deployment): {e}")
                # Continue execution - file saving is not critical
            
            return jsonify(complete_report)
            
        else:
            # All AI responses failed, return fallback
            logger.error("All AI models failed, using fallback report")
            
            fallback_report_str = create_fallback_report(session["summary"], session["chat_history"])
            fallback_report = json.loads(fallback_report_str)
            
            complete_report = {
                "success": True,
                "report": fallback_report,
                "session_summary": {
                    "session_id": session_id,
                    "total_questions": len(session["chat_history"]),
                    "categories_covered": session["asked_categories"],
                    "final_confidence": session["confidence"],
                    "generated_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    "note": "Generated using fallback due to AI model issues"
                }
            }
            
            return jsonify(complete_report)
            
    except Exception as e:
        logger.error(f"Unexpected error in diagnosis generation: {str(e)}")
        
        # Even if everything fails, provide a basic fallback
        try:
            fallback_report_str = create_fallback_report(session["summary"], session.get("chat_history", []))
            fallback_report = json.loads(fallback_report_str)
            
            return jsonify({
                "success": True,
                "report": fallback_report,
                "session_summary": {
                    "session_id": session_id,
                    "total_questions": len(session.get("chat_history", [])),
                    "categories_covered": session.get("asked_categories", []),
                    "final_confidence": session.get("confidence", 0),
                    "generated_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    "note": "Emergency fallback due to system errors"
                },
                "error_info": str(e)
            })
        except Exception as fallback_error:
            logger.error(f"Even fallback failed: {str(fallback_error)}")
            return jsonify({
                "success": False,
                "error": f"System error: {str(e)}",
                "session_id": session_id
            }), 500

@app.route('/session/<session_id>', methods=['GET'])
def get_session_info(session_id):
    session = sessions.get(session_id)
    if not session:
        return jsonify({"error": "Invalid session ID"}), 400
    
    return jsonify({
        "summary": session["summary"],
        "questions_asked": session["questions_asked"],
        "confidence": session["confidence"],
        "completed_categories": session["asked_categories"],
        "chat_history": session["chat_history"],
        "missing_info": session.get("missing_info", [])
    })

# Add a health check endpoint
@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint to verify API keys and model access"""
    status = {
        "status": "healthy",
        "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "models": {}
    }
    
    # Test each model quickly
    test_prompt = "Return just the word 'OK'"
    
    # Test Gemini
    try:
        gemini_response = get_gemini_response(test_prompt)
        status["models"]["gemini"] = "working" if "OK" in gemini_response else "error"
    except Exception as e:
        status["models"]["gemini"] = f"error: {str(e)}"
    
    # Test Groq
    try:
        groq_response = get_groq_response(test_prompt)
        status["models"]["groq"] = "working" if "OK" in groq_response else "error"
    except Exception as e:
        status["models"]["groq"] = f"error: {str(e)}"
    
    # Test OpenRouter
    try:
        openrouter_response = get_openrouter_response(test_prompt)
        status["models"]["openrouter"] = "working" if "OK" in openrouter_response else "error"
    except Exception as e:
        status["models"]["openrouter"] = f"error: {str(e)}"
    
    # Check if at least one model is working
    working_models = sum(1 for v in status["models"].values() if v == "working")
    if working_models == 0:
        status["status"] = "unhealthy"
        return jsonify(status), 500
    elif working_models < 3:
        status["status"] = "partial"
    
    return jsonify(status)

# Add debug endpoint for testing
@app.route('/debug/test-models', methods=['GET'])
def test_models():
    """Test endpoint to check individual model responses"""
    test_prompt = "Generate a simple JSON object with just {\"test\": \"success\"}"
    
    results = {
        "gemini": {"status": "unknown", "response": ""},
        "groq": {"status": "unknown", "response": ""},
        "openrouter": {"status": "unknown", "response": ""}
    }
    
    # Test Gemini
    try:
        gemini_response = get_gemini_response(test_prompt)
        results["gemini"]["response"] = gemini_response
        results["gemini"]["status"] = "success" if not gemini_response.startswith("[Gemini Error]") else "error"
    except Exception as e:
        results["gemini"]["status"] = "error"
        results["gemini"]["response"] = str(e)
    
    # Test Groq
    try:
        groq_response = get_groq_response(test_prompt)
        results["groq"]["response"] = groq_response
        results["groq"]["status"] = "success" if not groq_response.startswith("[Groq Error]") else "error"
    except Exception as e:
        results["groq"]["status"] = "error"
        results["groq"]["response"] = str(e)
    
    # Test OpenRouter
    try:
        openrouter_response = get_openrouter_response(test_prompt)
        results["openrouter"]["response"] = openrouter_response
        results["openrouter"]["status"] = "success" if not openrouter_response.startswith("[OpenRouter Error]") else "error"
    except Exception as e:
        results["openrouter"]["status"] = "error"
        results["openrouter"]["response"] = str(e)
    
    return jsonify({
        "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "test_prompt": test_prompt,
        "results": results
    })

# Add endpoint to clear old sessions (memory management)
@app.route('/admin/cleanup', methods=['POST'])
def cleanup_sessions():
    """Remove old sessions to prevent memory issues"""
    current_time = time.time()
    cutoff_time = current_time - (24 * 60 * 60)  # 24 hours ago
    
    sessions_to_remove = []
    for session_id, session_data in sessions.items():
        # Check if session is old (you might want to add timestamps to sessions)
        # For now, just keep the most recent 100 sessions
        pass
    
    # Keep only the most recent 100 sessions
    if len(sessions) > 100:
        sorted_sessions = sorted(sessions.items(), key=lambda x: x[1].get('questions_asked', 0), reverse=True)
        sessions.clear()
        for session_id, session_data in sorted_sessions[:100]:
            sessions[session_id] = session_data
        
        return jsonify({
            "message": f"Cleaned up sessions, kept {len(sessions)} most active sessions"
        })
    
    return jsonify({
        "message": f"No cleanup needed, {len(sessions)} sessions active"
    })

# Add error handler for 500 errors
@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Internal server error: {str(error)}")
    return jsonify({
        "success": False,
        "error": "Internal server error",
        "message": "An unexpected error occurred. Please try again."
    }), 500

# Add error handler for 404 errors
@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "success": False,
        "error": "Endpoint not found",
        "message": "The requested endpoint does not exist."
    }), 404

# --- Run App ---
if __name__ == '__main__':
    logger.info("Starting Flask medical app...")
    logger.info("Available endpoints:")
    logger.info("  POST /start - Start new session")
    logger.info("  GET /question - Get next question")
    logger.info("  POST /answer - Submit answer")
    logger.info("  GET /diagnosis - Get medical report")
    logger.info("  GET /health - Health check")
    logger.info("  GET /debug/test-models - Test AI models")
    
    app.run(debug=True, host='0.0.0.0', port=5000)