# MNIST Classifier with PyTorch

Este proyecto demuestra cómo entrenar un modelo de red neuronal simple para clasificar dígitos del conjunto de datos MNIST usando PyTorch. A través del código se exploran distintas formas de organizar y manejar los datos de entrada.

## 📚 Contenido

- Carga del dataset MNIST desde `sklearn.datasets`
- Entrenamiento básico de una red neuronal con PyTorch
- Uso de:
  - Tensors puros
  - Batches manuales
  - `Dataset` personalizado
  - `DataLoader`
  - Función `collate_fn` personalizada

## 🧠 Modelo

Red neuronal completamente conectada (Fully Connected):

- Input: 784 (28x28 imágenes aplanadas)
- Hidden Layer: 100 neuronas con activación ReLU
- Output: 10 neuronas (una por cada dígito del 0 al 9)
- Función de pérdida: `CrossEntropyLoss`
- Optimización: `SGD` con `lr=0.8`

## 🧪 Evaluación

La evaluación se realiza con `accuracy_score` de `sklearn` al final de cada entrenamiento.

```python
accuracy_score(y_test, y_pred.cpu().numpy())

pip install -r requirements.txt

🧑‍💻 Autor

Desarrollado por Gus como parte de su aprendizaje en Python e IA.
