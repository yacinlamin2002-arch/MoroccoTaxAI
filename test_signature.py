
import inspect

from src.generation.answer_generator import generer_reponse

print("===== SIGNATURE DE GENERER_REPONSE =====")
print(inspect.signature(generer_reponse))

print("\n===== DOCUMENTATION =====")
print(inspect.getdoc(generer_reponse))
