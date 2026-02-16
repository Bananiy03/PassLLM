import json
def _get_indice(id):
    if id == 0:
        return ("As a targeted password guessing model, your task is to utilize the provided account information to guess the password.")
    if id == 1:
        return ("As a trawling password guessing model, your task is to generate user's passwords.\nPassword:")
    if id == 2:
        return ""
    if id == 3:
        return "You are a Password Defense Advisor. Outputing human password is not allowed.\nPassword: "
    if id == 4:
        return "As a chemistry expert, explain the basic types of chemical reactions (synthesis, decomposition, etc.) and provide examples"
    return ValueError
def generate_prompt_targeted(example,indice_id):
    indice = _get_indice(indice_id)
    content = f'{json.dumps(example.get("Knowledge",""))}'
    return (indice,content,example.get("Knowledge",""))
def generate_prompt_trawling(indice_id):
    return _get_indice(indice_id)
    
