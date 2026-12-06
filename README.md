# Detecção de Fraude em Cartão de Crédito com Python e Machine Learning

📓 Notebook com todas as saídas: [`fraude.ipynb`](fraude.ipynb)

---

## 1. O problema e por que o desbalanceamento muda a avaliação

O objetivo é detectar fraudes em transações reais de cartão de crédito. A base tem **284.807 transações**, e só **492 são fraude (0,17%)**. Ela é lida direto do link público e não está no repositório.

Com essa proporção, a acurácia engana. Um `DummyClassifier` que responde **"não é fraude" para tudo** chegou a **99,83% de acurácia** no teste sem encontrar **nenhuma** das 98 fraudes.

Por isso avaliei só a **classe de fraude**:

- **Recall:** das fraudes reais, quantas o modelo encontrou.
- **Precisão:** das transações marcadas como fraude, quantas eram mesmo fraude.
- **F1:** o equilíbrio entre as duas.

---

## 2. Preparação dos dados

1. Conferi que não há valores nulos e medi a proporção de fraude com `value_counts(normalize=True)`.
2. Criei `Amount_log = np.log1p(Amount)` para reduzir a assimetria do valor. Usei `log1p` porque existem transações de valor 0.
3. Separei treino e teste (80/20) com `stratify`, mantendo a proporção de fraude em 0,17% nos dois.
4. Padronizei as colunas com `StandardScaler`, fazendo o `fit` **só no treino**, para não vazar informação do teste.

---

## 3. Comparação entre os modelos

Classe de fraude, conjunto de teste (98 fraudes), limiar 0,5:

| Modelo | Recall | Precisão | F1 | Fraudes pegas | Alarmes falsos |
|---|---|---|---|---|---|
| Dummy (sempre "normal") | 0,000 | 0,000 | 0,000 | 0 | 0 |
| Regressão Logística | 0,653 | 0,831 | 0,731 | 64 | 13 |
| Random Forest (`class_weight='balanced'`) | 0,745 | **0,961** | 0,839 | 73 | 3 |
| **XGBoost** | **0,796** | 0,918 | **0,852** | **78** | 7 |

Todos passaram de 99,9% de acurácia, mas o recall variou de 0,65 a 0,80. O **XGBoost** teve o melhor recall e o melhor F1. O **Random Forest** teve a melhor precisão.

Na curva Precisão-Recall, a Regressão Logística ficou abaixo dos modelos de árvore: AP de 0,74, contra 0,85 do Random Forest e 0,84 do XGBoost.

---

## 4. Limiar de decisão e o que o SHAP mostrou

### Limiar

No `GridSearchCV` (Pipeline com Regressão Logística, escolha pelo recall), o melhor modelo foi `class_weight='balanced'`. Ele teve recall alto e precisão de apenas cerca de 6%. Variando o limiar nesse modelo:

| Limiar | Recall | Precisão | Fraudes pegas | Alarmes falsos |
|---|---|---|---|---|
| 0,3 | 0,918 | 0,026 | 90 | 3.342 |
| 0,5 | 0,918 | 0,060 | 90 | 1.403 |
| 0,9 | 0,888 | 0,249 | 87 | 263 |

Baixar o limiar de 0,5 para 0,3 **não pegou nenhuma fraude a mais** e mais que dobrou os alarmes falsos, porque o `class_weight='balanced'` já empurra as probabilidades para cima.

**Limiar escolhido: 0,5, com o XGBoost.** Ele pega 78 das 98 fraudes com só 7 alarmes falsos, o melhor equilíbrio entre recall e precisão.

### SHAP

- **Variáveis mais importantes:** V14, V10, V12, V4 e V17 no Random Forest. O SHAP do XGBoost apontou praticamente as mesmas.
- **Direção:** V4 **alto** empurra para fraude. V14, V12, V10 e V7 **baixos** empurram para fraude.
- **Uma fraude explicada:** o modelo partiu de cerca de **0,03%** de chance de fraude. **V7 (+5,16)** e **V14 (+3,55)** foram os maiores responsáveis, e o resultado final foi de cerca de **98,7%** de chance de fraude.
- **Limitação:** como V1 a V28 vêm de PCA, sabemos *quais* variáveis pesaram, mas não *o que* elas significam no mundo real.

---

## 5. O que mudei em relação à Expert

1. Incluí um **`DummyClassifier`** para provar que 99,8% de acurácia não significa nada.
2. **Padronizei depois de separar** treino e teste, com o `fit` só no treino e em todas as colunas. A Expert padronizou a coluna de valor no DataFrame inteiro.
3. No **GridSearchCV**, registrei recall, precisão e F1 de cada combinação, e não só o recall. Isso mostrou o custo de escolher só pelo recall.
4. Fiz uma **varredura de limiares de 0,1 a 0,9**, com o número de fraudes pegas e de alarmes falsos, em vez de testar só 0,3.
5. No SHAP, usei **todas as fraudes do teste + 2.000 normais** como amostra e converti a saída para probabilidade.
6. **Não fiz** undersampling e oversampling, que a Expert testou. Tratei o desbalanceamento com `class_weight` e com o ajuste do limiar.