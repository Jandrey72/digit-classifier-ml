from matplotlib import pyplot as plt
from  sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import seaborn as sns
digits = load_digits()
x = digits.data
y = digits.target
clases = digits.target_names
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

#modelo 1--------------------------

modelo_arbol = DecisionTreeClassifier(random_state=0)
modelo_arbol.fit(x_train, y_train)
y_pred_arbol  = modelo_arbol.predict(x_test)

#modelo 2---------------------------
modelo_svm = SVC(kernel='linear', C=1)

modelo_svm.fit(x_train, y_train)
y_pred_svm = modelo_svm.predict(x_test)

print ("=== ARBOL De decision ===")
print ("Precision:", accuracy_score(y_test, y_pred_arbol))
print (classification_report(y_test, y_pred_arbol))
print ("\n=== SVM ===")
print (" Precision:", accuracy_score(y_test, y_pred_svm))
print (classification_report(y_test, y_pred_svm))

matriz = confusion_matrix(y_test, y_pred_arbol)
matriz_svm = confusion_matrix(y_test, y_pred_svm)

plt.figure(figsize=(12, 5))

plt.subplot(1,2,1)
sns.heatmap(matriz, annot=True, cmap="Greens")
plt.title("Matriz de arbol")
plt.xlabel("Predicciones")
plt.ylabel("Real")

plt.subplot(1,2,2)
sns.heatmap(matriz_svm, annot=True, cmap="Reds")
plt.title("SVM")
plt.xlabel("Predicciones")
plt.ylabel("Real")

plt.tight_layout()
plt.show()

plt.figure(figsize=(8,4))
for i in range (8) :
    plt.subplot(2,4,i+1)
    plt.imshow(digits.images[i], cmap="gray")
    plt.title(f"Etiqueta: { digits.target[i]}")
    plt.axis("off")
plt.tight_layout()
plt.show()



