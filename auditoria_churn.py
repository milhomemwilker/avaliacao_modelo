# ==========================================================
# AUDITORIA DE MODELO DE MACHINE LEARNING - CHURN
# Objetivo: avaliar o Random Forest sem alterar o modelo salvo.
# ==========================================================

# ETAPA 1 - Importar bibliotecas
from pathlib import Path
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score
)
from sklearn.metrics import (
    classification_report, accuracy_score, recall_score,
    precision_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve
)

# ETAPA 2 - Definir caminhos relativos ao arquivo Python
pasta = Path(__file__).resolve().parent
pasta_resultados = pasta / 'resultados'
pasta_resultados.mkdir(exist_ok=True)

# ETAPA 3 - Carregar dados e modelo previamente treinado
# Carregue arquivos PKL somente de fontes confiáveis.
df = pd.read_csv(pasta / 'churn_data.csv')
modelo = joblib.load(pasta / 'modelo_churn_v1.pkl')

# ETAPA 4 - Separar características e variável-alvo
X = df.drop('cancelou', axis=1)
y = df['cancelou']
rotulos = ['Permaneceu (0)', 'Cancelou (1)']

# ETAPA 5 - Reproduzir a divisão original: 80% treino, 20% teste
# A semente e a estratificação devem ser iguais às do treinamento.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ETAPA 6 - Obter previsões e probabilidades uma única vez
# Confirmar que a segunda coluna corresponde à classe positiva.
if list(modelo.classes_) != [0, 1]:
    raise ValueError('Classes inesperadas: esperado [0, 1].')
y_pred = modelo.predict(X_test)
y_proba = modelo.predict_proba(X_test)[:, 1]

# ETAPA 7 - Relatório de classificação original
print('\n' + '=' * 60)
print('RELATORIO DE CLASSIFICACAO')
print('=' * 60)
print(classification_report(y_test, y_pred, labels=[0, 1],
                            target_names=rotulos, digits=4, zero_division=0))

# ETAPA 8 - Calcular métricas originais
acuracia = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_proba)
# Referência: prever sempre a classe mais frequente.
acuracia_baseline = y_test.value_counts(normalize=True).max()

# ETAPA 9 - Apresentar resultados
print('\n' + '=' * 60)
print('RESULTADOS DA AUDITORIA')
print('=' * 60)
print(f'Total de clientes avaliados: {len(y_test)}')
print(f'Acuracia do modelo: {acuracia:.2%}')
print(f'Recall da classe 1: {recall:.2%}')
print(f'ROC AUC Score: {roc_auc:.4f}')
print(f'Acuracia de referencia: {acuracia_baseline:.2%}')


# ETAPA 9.1 - Validação cruzada estratificada

# Utilizo StratifiedKFold para dividir os dados de treinamento
# em cinco partes, mantendo a proporção das classes 0 e 1.
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Utilizo cross_val_score para avaliar o modelo em cinco rodadas.
# Em cada rodada, uma cópia do modelo é treinada e avaliada.
# Utilizo ROC AUC para medir a capacidade de classificação.
# Os dados de teste final não participam desta etapa.
# O modelo original salvo no arquivo PKL não é modificado.

print('\n' + '=' * 60)
print('VALIDACAO CRUZADA ESTRATIFICADA')
print('=' * 60)
print('Executando cinco rodadas...', flush=True)

resultados_cv = cross_val_score(
    modelo,
    X_train,
    y_train,
    cv=cv,
    scoring='roc_auc',
    n_jobs=1,
    error_score='raise'
)

# Utilizo enumerate para numerar e apresentar cada rodada.
for rodada, resultado in enumerate(resultados_cv, start=1):
    print(f'Rodada {rodada}: {resultado:.4f}')

# Utilizo mean para calcular o desempenho médio.
media_cv = resultados_cv.mean()

# Utilizo std para medir a variação entre as rodadas.
desvio_cv = resultados_cv.std()

print(f'Media ROC AUC: {media_cv:.4f}')
print(f'Desvio padrao: {desvio_cv:.4f}')
print(f'Menor ROC AUC: {resultados_cv.min():.4f}')
print(f'Maior ROC AUC: {resultados_cv.max():.4f}')


# ETAPA 10 - Preparar a matriz de confusão original
# Linhas: classes reais. Colunas: classes previstas.
matriz_original = confusion_matrix(y_test, y_pred, labels=[0, 1])
print('\n=== MATRIZ DE CONFUSAO ===')
print(matriz_original)

# ETAPA 11 - Gerar e salvar o gráfico da matriz original
fig1, ax1 = plt.subplots(figsize=(8, 6))
sns.heatmap(matriz_original, annot=True, fmt='d', cmap='Blues',
            xticklabels=rotulos, yticklabels=rotulos, ax=ax1)
ax1.set_title('Matriz de Confusao - Random Forest')
ax1.set_xlabel('Previsao do modelo')
ax1.set_ylabel('Resultado real')
fig1.tight_layout()
fig1.savefig(pasta_resultados / 'matriz_confusao.png', dpi=300,
             bbox_inches='tight')

# ETAPA 12 - Gerar e salvar a curva ROC
# A curva avalia o desempenho em diferentes limites de decisão.
fpr, tpr, _ = roc_curve(y_test, y_proba)
fig2, ax2 = plt.subplots(figsize=(8, 6))
ax2.plot(fpr, tpr, color='blue', linewidth=2,
         label=f'Random Forest (AUC = {roc_auc:.4f})')
ax2.plot([0, 1], [0, 1], color='gray', linestyle='--',
         label='Classificador aleatorio')
ax2.set_title('Curva ROC - Previsao de Churn')
ax2.set_xlabel('Taxa de falsos positivos')
ax2.set_ylabel('Taxa de verdadeiros positivos')
ax2.legend(loc='lower right')
ax2.grid(alpha=0.3)
fig2.tight_layout()
fig2.savefig(pasta_resultados / 'curva_roc.png', dpi=300,
             bbox_inches='tight')

# ETAPA 13 - Ajustar o threshold sem alterar o modelo
# Probabilidades iguais ou superiores a 35% recebem classe 1.
threshold = 0.35
y_pred_35 = (y_proba >= threshold).astype(int)

# ETAPA 14 - Gerar o novo relatório de classificação
print('\n' + '=' * 60)
print('CLASSIFICATION REPORT - THRESHOLD 0.35')
print('=' * 60)
print(classification_report(y_test, y_pred_35, labels=[0, 1],
                            target_names=rotulos, digits=4, zero_division=0))

# ETAPA 15 - Comparar métricas dos dois limites
# ROC AUC não muda porque as probabilidades continuam iguais.
comparacao = pd.DataFrame({
    'Threshold 0.50': [acuracia, precision, recall, f1, roc_auc],
    'Threshold 0.35': [
        accuracy_score(y_test, y_pred_35),
        precision_score(y_test, y_pred_35, zero_division=0),
        recall_score(y_test, y_pred_35, zero_division=0),
        f1_score(y_test, y_pred_35, zero_division=0),
        roc_auc
    ]
}, index=['Acuracia', 'Precision classe 1', 'Recall classe 1',
          'F1-score classe 1', 'ROC AUC'])
comparacao['Diferenca'] = comparacao['Threshold 0.35'] - comparacao['Threshold 0.50']
print('\n=== COMPARACAO ENTRE OS THRESHOLDS ===')
print(comparacao.round(4))

# ETAPA 16 - Comparar acertos, erros e impacto na retenção
matriz_35 = confusion_matrix(y_test, y_pred_35, labels=[0, 1])
print('\n=== MATRIZ ORIGINAL - THRESHOLD 0.50 ===')
print(matriz_original)
print('\n=== NOVA MATRIZ - THRESHOLD 0.35 ===')
print(matriz_35)
# ravel separa as quatro células na ordem VN, FP, FN, VP.
vn_original, fp_original, fn_original, vp_original = matriz_original.ravel()
vn_35, fp_35, fn_35, vp_35 = matriz_35.ravel()
print('\n=== IMPACTO NA RETENCAO DE CLIENTES ===')
print(f'Falsos negativos antes: {fn_original}')
print(f'Falsos negativos depois: {fn_35}')
print(f'Cancelamentos adicionais identificados: {vp_35 - vp_original}')
print(f'Falsos positivos adicionais: {fp_35 - fp_original}')
if fn_original > 0:
    print(f'Reducao dos falsos negativos: {(fn_original - fn_35) / fn_original:.2%}')

# ETAPA 17 - Gerar gráfico comparativo
# A mesma escala de cores permite comparar as matrizes visualmente.
valor_maximo = max(matriz_original.max(), matriz_35.max())
fig3, eixos = plt.subplots(1, 2, figsize=(14, 6))
for eixo, matriz, titulo in zip(eixos, [matriz_original, matriz_35],
                               ['Threshold 0.50', 'Threshold 0.35']):
    sns.heatmap(matriz, annot=True, fmt='d', cmap='Blues',
                vmin=0, vmax=valor_maximo, xticklabels=rotulos,
                yticklabels=rotulos, ax=eixo)
    eixo.set_title(titulo)
    eixo.set_xlabel('Previsao do modelo')
    eixo.set_ylabel('Resultado real')
fig3.suptitle('Comparacao das Matrizes de Confusao', fontsize=16)
fig3.tight_layout()
fig3.savefig(pasta_resultados / 'comparacao_threshold.png', dpi=300,
             bbox_inches='tight')
print('\nGrafico comparativo salvo com sucesso!')
print('Graficos salvos em:', pasta_resultados)

# ETAPA 18 - Exibir todas as figuras somente após concluir os cálculos
# show pode bloquear a execução até que as janelas sejam fechadas.
plt.show()
