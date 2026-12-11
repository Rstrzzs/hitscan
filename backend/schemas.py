import math
from typing import Any
from pydantic import BaseModel,Field,model_validator,ConfigDict
from src.data import FEATURES,NUMERIC,BINARY

def validate_game(game):
    if not game or not any(c in FEATURES and value is not None and value!='' for c,value in game.items()):raise ValueError('Укажите хотя бы одну характеристику игры.')
    unknown=set(game)-set(FEATURES)-{'id'}
    if unknown:raise ValueError('Неизвестные поля: '+', '.join(sorted(unknown)))
    for c in NUMERIC:
        value=game.get(c)
        if value is None or value=='':continue
        if isinstance(value,bool):continue
        try:
            if not math.isfinite(float(value)):raise ValueError()
        except (ValueError,TypeError):raise ValueError(f'«{c}»: требуется конечное число или null.')
        if c in BINARY and float(value) not in [0,1]:raise ValueError(f'«{c}»: допустимы только 0, 1 или null.')
    for c,value in game.items():
        if c not in NUMERIC and value is not None:
            if not isinstance(value,str):raise ValueError(f'«{c}»: требуется строка.')
            if len(value)>300:raise ValueError(f'«{c}»: не более 300 символов.')
    return game

class PredictRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    game:dict[str,Any]
    false_positive_cost:float=Field(default=1,gt=0,le=1e9)
    false_negative_cost:float=Field(default=4,gt=0,le=1e9)
    @model_validator(mode='after')
    def valid(self):validate_game(self.game);return self

class BatchRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    games:list[dict[str,Any]]=Field(min_length=1,max_length=2000)
    false_positive_cost:float=Field(default=1,gt=0,le=1e9)
    false_negative_cost:float=Field(default=4,gt=0,le=1e9)
    @model_validator(mode='after')
    def valid(self):
        for i,g in enumerate(self.games):
            try:validate_game(g)
            except ValueError as e:raise ValueError(f'Строка {i+1}: {e}')
        return self

class ScenarioRequest(PredictRequest):
    changes:dict[str,Any]
    @model_validator(mode='after')
    def valid_changes(self):
        allowed={'Цена в долларах','Цена в евро','Цена в фунтах','Добавления в список желаемого (тыс.)','Просмотры трейлера (тыс.)','Количество поддерживаемых языков','Бюджет издателя (тыс.)','Многопользовательский режим','Ранний доступ'}
        if set(self.changes)-allowed:raise ValueError('Сценарий содержит недоступные для изменения поля.')
        if self.changes:validate_game({**self.game,**self.changes})
        return self

class Contribution(BaseModel):
    feature:str
    value:float
    input:Any=None

class PredictionResponse(BaseModel):
    probability:float
    competition_probability:float
    decision:bool
    threshold:float
    recommendations:list[str]
    explanation:list[Contribution]
    explanation_method:str
    explanation_model:str
    explanation_base:float|None=None
    explanation_output:float|None=None
    comparables:list[dict[str,Any]]
    warnings:list[str]
    model_version:str
    missing_count:int
    expected_cost:dict[str,float]
    title:str

class BatchResponse(BaseModel):
    predictions:list[PredictionResponse]
    model_version:str

class ScenarioResponse(BaseModel):
    baseline:PredictionResponse
    scenario:PredictionResponse
    delta:float
    changes:dict[str,Any]
    note:str
