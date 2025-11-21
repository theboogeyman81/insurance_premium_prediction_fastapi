from fastapi import FastAPI
from fastapi.responses import JSONResponse 
from model.predict import predict_output
from schema.user_input import UserInput
from schema.user_input import UserInput
from schema.prediction_response import PredictionResponse
from model.predict import predict_output , model ,Model_Version

app = FastAPI()

@app.get("/")
def home_page():
    return {"message" : "Insurance_Premium_Prediction_FastApi"}


#machine_readable
@app.get('/health_check')
def health_check():
    return {
        "status": "ok", 
        "version": Model_Version,
        "model_loaded" :model is not None
    }

@app.post('/predict' , response_model = PredictionResponse)
def perdict_permium(data : UserInput):

    user_input = {
        'bmi' : data.bmi,
        'age_group' : data.age_group,
        'lifestyle_risk' : data.lifestyle_risk,
        'city_tier' : data.city_tier,
        'income_lpa' : data.income_lpa,
        'occupation' : data.occupation
    }

    try:

        prediction = predict_output([user_input])

        return JSONResponse(status_code = 200 , content={'predicted_category':prediction})
    
    except Exception as e :

        return JSONResponse(status_code = 500 , content=str(e)) 


