import json
from pathlib import Path
from fastapi import FastAPI,Request
from fastapi.responses import JSONResponse,FileResponse
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from src.data import ROOT,FEATURES
from .schemas import *
from .service import resources,schema,clean_record,predict_games

app=FastAPI(title='HITSCAN — прогноз успеха игры',version='1.0',description='Локальный прогноз на обученной модели. Документация API.')

@app.exception_handler(RequestValidationError)
async def validation_error(request:Request,exc):
    translations={'missing':'Обязательное поле отсутствует.','greater_than':'Значение должно быть положительным.','less_than_equal':'Превышено максимально допустимое значение.','too_short':'Список не должен быть пустым.','too_long':'Превышен допустимый размер списка.','extra_forbidden':'Передано неизвестное поле запроса.','float_parsing':'Требуется число.','finite_number':'Требуется конечное число.','dict_type':'Требуется объект с характеристиками игры.','list_type':'Требуется список игр.','json_invalid':'Некорректный JSON.'}
    return JSONResponse(status_code=422,content={'detail':'Проверьте входные данные.','errors':[{'field':'.'.join(map(str,e['loc'])),'message':translations.get(e['type'],str(e['msg']).replace('Value error, ',''))} for e in exc.errors()]})

@app.exception_handler(RuntimeError)
async def model_error(request:Request,exc):return JSONResponse(status_code=503,content={'detail':str(exc)})

@app.exception_handler(Exception)
async def unexpected_error(request:Request,exc):
    import logging
    logging.getLogger('hitscan').exception('Ошибка обработки запроса',exc_info=exc)
    return JSONResponse(status_code=500,content={'detail':'Внутренняя ошибка сервиса. Проверьте согласованность артефактов и перезапустите сервер.'})

@app.get('/api/health')
def health():
    available=(ROOT/'artifacts/delivery/blend_75.joblib').exists()
    return {'status':'ok' if available else 'model_missing','model_ready':available}

@app.get('/api/model-info')
def model_info():return resources()[2]

@app.get('/api/schema')
def get_schema():return schema()

@app.get('/api/analytics')
def analytics():
    data=json.loads((ROOT/'reports/delivery/analytics.json').read_text(encoding='utf-8'))
    if data.get('version',resources()[2]['version'])!=resources()[2]['version']:
        raise RuntimeError('Модель обновлена. Перезапустите сервер для согласованной загрузки новой версии.')
    return data

@app.get('/api/examples')
def examples():return [clean_record(r) for r in resources()[1][FEATURES].sample(6,random_state=42).to_dict(orient='records')]

@app.post('/api/predict',response_model=PredictionResponse)
def predict(request:PredictRequest):return predict_games([request.game],request.false_positive_cost,request.false_negative_cost)[0]

@app.post('/api/predict-batch',response_model=BatchResponse)
def predict_batch(request:BatchRequest):
    predictions=predict_games(request.games,request.false_positive_cost,request.false_negative_cost,details=False)
    return {'predictions':predictions,'model_version':resources()[2]['version']}

@app.post('/api/compare',response_model=BatchResponse)
def compare(request:BatchRequest):
    if len(request.games)>12:return JSONResponse(status_code=422,content={'detail':'Сравнивайте не более 12 игр одновременно.'})
    return {'predictions':predict_games(request.games,request.false_positive_cost,request.false_negative_cost),'model_version':resources()[2]['version']}

@app.post('/api/scenario',response_model=ScenarioResponse)
def scenario(request:ScenarioRequest):
    updated={**request.game,**request.changes}
    base,new=predict_games([request.game,updated],request.false_positive_cost,request.false_negative_cost)
    return {'baseline':base,'scenario':new,'delta':new['probability']-base['probability'],'changes':request.changes,'note':'Гипотетическая оценка модели; причинный эффект не установлен.'}

dist=ROOT/'frontend/dist'
if dist.exists():
    app.mount('/assets',StaticFiles(directory=dist/'assets'),name='assets')
    @app.get('/{path:path}',include_in_schema=False)
    def frontend(path:str):
        if path.startswith('api/'):return JSONResponse(status_code=404,content={'detail':'Метод API не найден.'})
        return FileResponse(dist/'index.html')
