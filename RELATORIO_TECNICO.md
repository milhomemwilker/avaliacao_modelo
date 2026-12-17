# Auditoria de modelo de Machine Learning — Churn

**Atividade de sala de aula | Curso de Inteligência Artificial Generativa**  
**Autor:** Wilker Milhomem  
**Status:** avaliação original, validação cruzada e ajuste do threshold concluídos e validados no Ubuntu.

Em 600 casos de teste, reduzir o limite de decisão de 50% para 35% identificou **34 cancelamentos a mais** e gerou **29 alarmes falsos adicionais**. O recall passou de 61,90% para 78,10%.

![Comparação dos limites de decisão](resultados/comparacao_threshold.png)

## Guia didático — entendendo o projeto

### O que significa Churn?

**Churn** é o cancelamento de um serviço por um cliente. Imagine uma operadora de telecomunicações: clientes com muitas reclamações, vários chamados de suporte e baixa satisfação podem apresentar risco maior de cancelamento. O propósito do modelo é **estimar esse risco**, ajudando a equipe a priorizar análises e ações de retenção — sem substituir decisões humanas.

O problema é de **classificação supervisionada**: o algoritmo aprende com exemplos históricos em que o resultado já é conhecido. A coluna `cancelou` é o alvo (`0` = permaneceu; `1` = cancelou); as outras cinco colunas são as características usadas na previsão.

### Como a solução funciona?

```mermaid
flowchart TD
    A[Base de clientes: churn_data.csv] --> B[Separação entre entradas e alvo]
    B --> C[Divisão estratificada: 80% treino / 20% teste]
    C --> D[Pipeline: StandardScaler + Random Forest]
    D --> E[Modelo já treinado: modelo_churn_v1.pkl]
    E --> F[Auditoria: auditoria_churn.py]
    F --> G[Métricas, matrizes e curva ROC]
    F --> H[Comparação de thresholds: 50% e 35%]
    F --> I[Validação cruzada estratificada: 5 rodadas]
```

**Importante:** este repositório disponibiliza o **modelo previamente treinado e a auditoria**. O script de treinamento e a interface Streamlit foram trabalhados em outra etapa do projeto e **não estão incluídos aqui**. A auditoria treina cópias temporárias do pipeline durante a validação cruzada, sem modificar o arquivo `.pkl`.

### Por que não basta medir a acurácia?

Dos **600 clientes de teste**, **390 permaneceram** e **210 cancelaram**. Prever que ninguém cancelará já produziria **65% de acurácia**, mas deixaria de identificar todos os cancelamentos. O modelo original acertou **77,83%** dos casos; mesmo assim, deixou passar **80 dos 210 cancelamentos**. Por isso, avaliamos também **precision**, **recall**, **F1-score**, **ROC AUC** e a **matriz de confusão**.

### O que mudou com o limite de 35%?

O **threshold** é a probabilidade mínima a partir da qual o cliente é classificado como potencial cancelamento. Ao reduzir de **50% para 35%**, o mesmo modelo passou a identificar **164 cancelamentos**, em vez de **130**: foram **34 identificações adicionais**. Em compensação, os falsos positivos passaram de **53 para 82**. Esse equilíbrio entre oportunidades de retenção e contatos desnecessários precisa ser avaliado pelo negócio.

### Como reproduzir a auditoria

1. Instale uma versão do Python compatível com as dependências e com o modelo serializado (consulte a seção de ambiente abaixo).
2. Clone o repositório, crie e ative um ambiente virtual `.venv`.
3. Instale as dependências com `python -m pip install -r requirements.txt`.
4. Execute `python auditoria_churn.py`.
5. Confira os relatórios no terminal e os gráficos na pasta `resultados/`.

> **Uso educacional:** os resultados descrevem esta amostra e não comprovam eficácia em clientes reais. Antes de qualquer uso operacional, avalie dados independentes, custos das intervenções, qualidade dos dados e possíveis vieses.

---

## 1. Contexto e objetivo

Uma operadora de telecomunicações está perdendo clientes e suspendeu o uso de seu modelo de previsão de cancelamento (churn). A atividade consiste em investigar o desempenho do modelo existente, identificar limitações e elaborar um parecer técnico que ajude a liderança a decidir sobre seu uso.

O objetivo não é treinar novamente o modelo, mas auditar suas previsões, analisar métricas além da acurácia, visualizar os erros e comparar os limites de decisão de 50% e 35%.

## 2. Estrutura do projeto

```text
avaliacao_modelo/
├── requirements.txt             # Versões validadas no Ubuntu
├── conclusao.txt                # Parecer técnico
├── matriz_auditoria.png         # Matriz original
├── auditoria_churn.py           # Código de auditoria comentado
├── churn_data.csv               # Base original
├── modelo_churn_v1.pkl          # Modelo previamente treinado
├── resultados/
│   ├── matriz_confusao.png
│   ├── curva_roc.png
│   ├── comparacao_threshold.png
│   └── validacao_cruzada.log
├── RELATORIO_TECNICO.md
└── README.md
```

Os gráficos são gerados automaticamente pelo script. O ambiente `.venv` deve ser criado em cada computador, não copiado entre sistemas operacionais. Um backup `.bak` do script pode ser mantido localmente.

## 3. Ambiente e dependências

O projeto foi iniciado no Windows 11, utilizando VS Code e PowerShell, e posteriormente executado no Ubuntu com Bash. Foi adotado Python 3.12 (3.12.0 confirmado no Windows), embora também houvesse Python 3.15 instalado inicialmente.

| Biblioteca | Versão registrada no ambiente Windows | Finalidade |
|---|---|---|
| pandas | 3.1.2 | Leitura e manipulação de dados |
| numpy | 2.5.5 | Operações numéricas (dependência) |
| scikit-learn | 1.10.0 | Divisão dos dados e métricas |
| joblib | 1.6.0 | Carregamento do modelo |
| matplotlib | 3.11.2 | Geração e gravação de gráficos |
| seaborn | 0.13.2 | Mapas de calor |
| scipy | 1.18.1 | Dependência científica |

As versões acima foram registradas durante a atividade; a lista exata de versões no Ubuntu não foi apresentada. Para reproduzir o ambiente, confirme a disponibilidade das versões e a compatibilidade com o modelo salvo.

### 3.1. Configuração no Windows

No PowerShell, dentro da pasta do projeto:

```powershell
py -0p
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe --version
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

A política de execução foi alterada somente para o processo atual, evitando uma mudança permanente. Caso não seja permitido ativar scripts, utilize diretamente `.\.venv\Scripts\python.exe`.

### 3.2. Configuração no Ubuntu

Com Python 3.12 e seu módulo `venv` disponíveis:

```bash
cd ~/Documentos/avaliacao_modelo
python3.12 --version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

No VS Code, selecione o interpretador da `.venv` usando `Python: Select Interpreter` na paleta de comandos (`Ctrl+Shift+P`).

### 3.3. Verificações realizadas

```bash
python --version
python -c "import sys; print(sys.executable)"
python -m pip list
python -c "import sklearn, pandas, joblib, matplotlib, seaborn; print('Todas as bibliotecas importadas com sucesso!')"
python -m pip check
```

No Windows, os imports foram bem-sucedidos e o `pip check` retornou `No broken requirements found.`. Para registrar as versões do ambiente atual sem sobrescrever o arquivo versionado, execute `python -m pip freeze > requirements-local.txt` (arquivo opcional, não incluído nesta entrega).

## 4. Base de dados e modelo original

A base possui 3.000 registros e cinco características de entrada:

| Coluna | Significado |
|---|---|
| tempo_contrato | Tempo de contrato do cliente |
| valor_mensal | Valor mensal da assinatura |
| reclamacoes | Quantidade de reclamações |
| nota_satisfacao | Nota de satisfação |
| chamados_suporte | Quantidade de chamados de suporte |
| cancelou | Variável-alvo: 0 = permaneceu; 1 = cancelou |

O arquivo `modelo_churn_v1.pkl` contém um `Pipeline` com `StandardScaler` e `RandomForestClassifier`. A inspeção confirmou as classes `[0, 1]`, cinco características e suporte a `predict_proba`.

```python
Pipeline([
    ('padronizador', StandardScaler()),
    ('classificador', RandomForestClassifier(
        n_estimators=300, min_samples_split=3,
        random_state=42, n_jobs=-1
    ))
])
```

O script original `model-creator1.py` foi consultado para recuperar os parâmetros de treinamento. A auditoria carrega o modelo original para avaliar o teste. Na validação cruzada, o Scikit-learn treina cópias temporárias do pipeline, sem sobrescrever o PKL. Carregue arquivos PKL somente de fontes confiáveis, pois a desserialização pode executar código.

## 5. Integridade e reprodução da divisão dos dados

Foi comparado o SHA-256 do CSV original e da cópia utilizada na auditoria, com hashes idênticos:

```text
FF263716227E97F65CAB8FB6357A4CA5C96B4A5F9047F378FA655887815890B3
```

Comandos de conferência:

```powershell
Get-FileHash -Algorithm SHA256 -Path @(
    ".\churn_data.csv",
    "$env:USERPROFILE\Documents\IA_GENERATIVA\A02_01_projeto\churn_data.csv"
)
```

```bash
sha256sum churn_data.csv
```

A divisão original foi reproduzida:

```python
X = df.drop('cancelou', axis=1)
y = df['cancelou']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

| Conjunto | Registros |
|---|---:|
| Total | 3.000 |
| Treinamento (80%) | 2.400 |
| Teste (20%) | 600 |
| Classe 0 no teste | 390 (65%) |
| Classe 1 no teste | 210 (35%) |

A verificação anterior registrou 2.400 amostras no padronizador, médias e variâncias compatíveis e zero registros em comum na checagem de treino e teste. Essas evidências apoiam a reprodução da divisão, mas não constituem prova absoluta de ausência de vazamento de dados ou duplicidades de conteúdo. Essas verificações foram realizadas separadamente e não integram todas elas o script final.

## 6. Etapas do código de auditoria

| Etapa | Descrição |
|---:|---|
| 1 | Importar bibliotecas |
| 2 | Definir caminhos relativos e pasta de resultados |
| 3 | Carregar CSV e modelo treinado |
| 4 | Separar características e variável-alvo |
| 5 | Reproduzir divisão original |
| 6 | Validar classes e obter previsões e probabilidades |
| 7 | Gerar relatório de classificação original |
| 8 | Calcular métricas e baseline |
| 9 | Apresentar resultados |
| 9.1 | Executar validação cruzada estratificada e calcular média e desvio padrão do ROC AUC |
| 10 | Calcular matriz de confusão original |
| 11 | Gerar e salvar gráfico da matriz |
| 12 | Gerar e salvar curva ROC |
| 13 | Aplicar threshold de 0,35 |
| 14 | Gerar novo relatório de classificação |
| 15 | Comparar métricas dos dois limites |
| 16 | Comparar matrizes e impacto na retenção |
| 17 | Gerar gráfico comparativo com escala de cores comum |
| 18 | Exibir todas as figuras ao final |

## 7. Avaliação original — além da acurácia

Foram utilizados `classification_report`, `accuracy_score`, `precision_score`, `recall_score`, `f1_score` e `roc_auc_score`. A classe positiva é o cancelamento (1).

```python
y_pred = modelo.predict(X_test)
y_proba = modelo.predict_proba(X_test)[:, 1]
roc_auc = roc_auc_score(y_test, y_proba)
```

| Classe | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Permaneceu (0) | 0,8082 | 0,8641 | 0,8352 | 390 |
| Cancelou (1) | 0,7104 | 0,6190 | 0,6616 | 210 |
| Macro avg | 0,7593 | 0,7416 | 0,7484 | 600 |
| Weighted avg | 0,7739 | 0,7783 | 0,7744 | 600 |

Acurácia: **77,83%**. Baseline da classe majoritária: **65%**. ROC AUC: **0,8543**.

- Acurácia: proporção total de acertos.
- Precision: entre os clientes sinalizados como cancelamento, quantos realmente cancelaram.
- Recall: entre os clientes que cancelaram, quantos foram identificados.
- F1-score: média harmônica entre Precision e Recall.
- Support: quantidade de exemplos reais de cada classe.
- ROC AUC: capacidade de ordenar casos positivos acima dos negativos, considerando diferentes limites; não é acurácia nem medida de calibração.

**Resposta à atividade:** o Recall da classe 1 foi de 61,90%. Olhar apenas a acurácia pode enganar porque 65% dos clientes permaneceram. Um modelo que previsse sempre permanência já teria 65% de acertos, mas não identificaria nenhum cancelamento. O modelo avaliado deixou de identificar 80 dos 210 cancelamentos, o que é relevante para o negócio.

### 7.1. Validação cruzada estratificada

Executada em 17/12/2026 para avaliar a consistência do pipeline em diferentes divisões dos dados de treinamento.

#### Configuração

- Cinco divisões estratificadas, com embaralhamento e random_state=42.
- 2.400 registros de treinamento: 1.920 para ajuste e 480 para validação em cada rodada.
- Os 600 registros de teste não participaram da validação cruzada.

```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
resultados_cv = cross_val_score(
    modelo, X_train, y_train, cv=cv,
    scoring="roc_auc", n_jobs=1, error_score="raise"
)
```

O StratifiedKFold preserva aproximadamente as proporções das classes. O cross_val_score treina cópias do pipeline, ajustando StandardScaler e Random Forest apenas com os dados de treinamento de cada divisão.

#### Resultados

| Rodada | ROC AUC |
|---|---:|
| 1 | 0,8237 |
| 2 | 0,8301 |
| 3 | 0,8026 |
| 4 | 0,8418 |
| 5 | 0,8511 |
| **Média** | **0,8299** |
| **Desvio padrão** | **0,0166** |
| Mínimo | 0,8026 |
| Máximo | 0,8511 |

A baixa dispersão sugere consistência nos dados avaliados. O ROC AUC no teste foi 0,8543, diferença de 0,0244 em relação à média. Essa diferença isolada não comprova nem descarta overfitting. A validação cruzada não garante desempenho em produção nem valida especificamente o threshold de 35%.

#### Integridade e execução

Os hashes SHA-256 do CSV e do PKL foram conferidos antes e depois da auditoria, sem alterações. A sintaxe Python foi validada com py_compile. A execução com MPLBACKEND=Agg gerou os gráficos; o aviso de plt.show() em modo não interativo não impediu a conclusão.

Registro: [validacao_cruzada.log](resultados/validacao_cruzada.log).

## 8. Matriz de confusão e curva ROC

Linhas representam classes reais; colunas representam classes previstas, na ordem 0 e 1.

| Real / previsto | Permaneceu (0) | Cancelou (1) |
|---|---:|---:|
| Permaneceu (0) | 337 (VN) | 53 (FP) |
| Cancelou (1) | 80 (FN) | 130 (VP) |

VN = verdadeiro negativo; FP = falso positivo; FN = falso negativo; VP = verdadeiro positivo.

O erro mais preocupante para retenção é o falso negativo: um cliente que cancelou, mas não foi sinalizado pelo modelo. Falsos positivos também importam, pois podem gerar ofertas ou contatos desnecessários.

![Matriz de confusão original](resultados/matriz_confusao.png)

A curva ROC relaciona a taxa de verdadeiros positivos com a taxa de falsos positivos em diferentes limites. O AUC de 0,8543 indica boa capacidade de discriminação nesta amostra, acima da referência aleatória de 0,5.

![Curva ROC](resultados/curva_roc.png)

## 9. Ajuste da régua de decisão (Threshold)

O limite padrão do classificador binário é aproximadamente 50% (em empate, `predict()` pode escolher a classe 0). A atividade solicitou testar 35%, mantendo o modelo e as probabilidades originais.

```python
threshold = 0.35
y_pred_35 = (y_proba >= threshold).astype(int)
```

### 9.1. Novo relatório de classificação

| Classe | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Permaneceu (0) | 0,8701 | 0,7897 | 0,8280 | 390 |
| Cancelou (1) | 0,6667 | 0,7810 | 0,7193 | 210 |
| Macro avg | 0,7684 | 0,7853 | 0,7736 | 600 |
| Weighted avg | 0,7989 | 0,7867 | 0,7899 | 600 |

### 9.2. Comparação das métricas

| Indicador | 50% | 35% | Variação |
|---|---:|---:|---:|
| Acurácia | 77,83% | 78,67% | +0,83 p.p. |
| Precision classe 1 | 71,04% | 66,67% | −4,37 p.p. |
| Recall classe 1 | 61,90% | 78,10% | +16,19 p.p. |
| F1-score classe 1 | 66,16% | 71,93% | +5,77 p.p. |
| ROC AUC | 0,8543 | 0,8543 | 0 |

Variações calculadas antes do arredondamento. O ROC AUC permanece igual porque as probabilidades utilizadas não mudaram.

### 9.3. Comparação das matrizes

```text
Threshold 0.50       Threshold 0.35
[[337  53]           [[308  82]
 [ 80 130]]           [ 46 164]]
```

| Indicador | 50% | 35% | Diferença |
|---|---:|---:|---:|
| Verdadeiros negativos | 337 | 308 | −29 |
| Falsos positivos | 53 | 82 | +29 |
| Falsos negativos | 80 | 46 | −34 |
| Verdadeiros positivos | 130 | 164 | +34 |
| Total de acertos | 467 | 472 | +5 |
| Clientes sinalizados | 183 | 246 | +63 |

![Comparação dos thresholds](resultados/comparacao_threshold.png)

A redução dos falsos negativos foi de `(80 - 46) / 80 = 42,50%`.

**Resposta à atividade:** ao reduzir o limite de 50% para 35%, o Recall aumentou de 61,90% para 78,10% e a Precision caiu de 71,04% para 66,67%. Na minha opinião, faz sentido testar essa mudança para retenção, pois conseguimos identificar mais 34 clientes que cancelaram, embora outros 29 clientes tenham sido sinalizados incorretamente. Isso cria oportunidades de retenção, mas não garante que os clientes sejam recuperados. É necessário considerar os custos das ações.

## 10. Problemas encontrados e soluções

| Problema | Solução ou situação |
|---|---|
| Python 3.15 era o padrão | Selecionado Python 3.12 explicitamente e criada `.venv` |
| Instalação inicial fora do ambiente virtual | Bibliotecas instaladas na `.venv` do projeto |
| Aviso de scripts fonttools fora do PATH | Não impedia os imports; não foi necessário alterar o PATH global |
| PowerShell bloqueava `Activate.ps1` | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` |
| Código Python executado diretamente no PowerShell | Código transferido para arquivo `.py` e executado pelo interpretador |
| Pasta inicialmente sem CSV e PKL | Arquivos originais adicionados ao projeto e CSV conferido por hash |
| Necessidade de recuperar divisão original | Consultado `model-creator1.py` e reproduzidos os parâmetros |
| `plt.show()` antes do ajuste do threshold | Movido para a última etapa, evitando bloqueio antes dos demais cálculos |
| Imports espalhados e cálculos repetidos | Imports centralizados; probabilidades, matriz original e AUC reutilizados |
| Código duplicado para gráficos comparativos | Utilizado laço `for` com escala comum de cores |
| Oito itens na aba Problems do VS Code | Não impediram a execução; origem ainda não confirmada |

O script corrigido também valida a ordem das classes, utiliza `zero_division=0` nas métricas aplicáveis e calcula falsos positivos adicionais e redução dos falsos negativos.

## 11. Como executar e validar

Com a `.venv` ativa e os arquivos na pasta do projeto:

```bash
python -m py_compile auditoria_churn.py
python auditoria_churn.py
```

O primeiro comando verifica a sintaxe; o segundo realiza a auditoria. Os três gráficos são salvos antes de `plt.show()`, que pode aguardar o fechamento das janelas em ambientes gráficos.

No Ubuntu:

```bash
ls -lh resultados/
xdg-open resultados/comparacao_threshold.png
```

No Windows:

```powershell
Get-ChildItem .\resultados
Invoke-Item .\resultados\comparacao_threshold.png
```

Resultado esperado, confirmado na execução da versão corrigida no Ubuntu:

```text
Falsos negativos antes: 80
Falsos negativos depois: 46
Cancelamentos adicionais identificados: 34
Falsos positivos adicionais: 29
Reducao dos falsos negativos: 42.50%

Grafico comparativo salvo com sucesso!
```

Os resultados originais foram reproduzidos no Windows e no Ubuntu. Os três arquivos PNG foram visualizados e conferidos. As imagens referenciadas neste README são os gráficos gerados localmente, não capturas de tela incorporadas ao arquivo.

## 12. Parecer técnico e recomendações

O modelo Random Forest superou a referência da classe majoritária e apresentou ROC AUC de 0,8543. Entretanto, no limite original, identificou apenas 61,90% dos cancelamentos. O limite de 35% melhorou o Recall, o F1-score e a acurácia nesta avaliação, com redução da Precision e aumento dos falsos positivos.

Entre os dois limites avaliados, 35% é o candidato mais interessante para a estratégia de retenção. Não recomendamos liberar o modelo automaticamente para produção apenas com esses resultados: o mesmo conjunto de teste foi utilizado para comparar os limites, de modo que a escolha deve ser confirmada em dados independentes.

A validação cruzada apresentou ROC AUC médio de 0,8299 e desvio padrão de 0,0166, sugerindo consistência nos dados avaliados. Não há indicação imediata de novo treinamento nesta auditoria.

Próximos passos recomendados (ainda não executados):

- Selecionar o threshold em uma base de validação e confirmar o resultado em teste independente, preferencialmente posterior no tempo.
- Avaliar custos de contatos e descontos, receita em risco e efetividade real das campanhas de retenção.
- Verificar calibração das probabilidades, possíveis vazamentos e desempenho em diferentes perfis de clientes.
- Monitorar mudanças na distribuição dos dados e no desempenho após eventual implantação.
- Investigar os avisos do VS Code e registrar as dependências do ambiente Ubuntu.

## 13. Documentação oficial para consulta

- [Scikit-learn — train_test_split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html)
- [Scikit-learn — classification_report](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html)
- [Scikit-learn — roc_auc_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html)
- [Scikit-learn — confusion_matrix](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html)
- [Scikit-learn — roc_curve](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html)
- [Scikit-learn — ajuste do threshold](https://scikit-learn.org/stable/modules/classification_threshold.html)
- [Scikit-learn — persistência de modelos](https://scikit-learn.org/stable/model_persistence.html)
- [Matplotlib — pyplot.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html)
- [Matplotlib — Figure.savefig](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html)
- [Seaborn — heatmap](https://seaborn.pydata.org/generated/seaborn.heatmap.html)
- [Python — venv](https://docs.python.org/3.12/library/venv.html)

- [Scikit-learn — StratifiedKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html)
- [Scikit-learn — cross_val_score](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_score.html)
- [Scikit-learn — validação cruzada](https://scikit-learn.org/stable/modules/cross_validation.html)

## 14. Status da atividade

- [x] Preparação e validação do ambiente
- [x] Inspeção do modelo e integridade do CSV
- [x] Reprodução da divisão original
- [x] Relatório de classificação, Recall e ROC AUC
- [x] Validação cruzada estratificada em cinco rodadas
- [x] Média e desvio padrão do ROC AUC calculados
- [x] Integridade do CSV e PKL verificada após execução
- [x] Matriz de confusão e curva ROC
- [x] Ajuste do threshold e comparação dos resultados
- [x] Correção e comentários no código
- [x] Validação dos gráficos e execução corrigida no Ubuntu
- [x] Documentação e parecer técnico até a questão 4
- [x] Investigação dos avisos do VS Code
- [ ] Validação independente para eventual uso em produção

---

Projeto acadêmico de auditoria de Machine Learning. A documentação consolida os testes realizados até esta etapa; não representa certificação de prontidão para produção.

## 15. Validação final do ambiente

Data: 16/12/2026

### Ambiente Ubuntu

- Python: 3.14.4
- Ambiente virtual: .venv
- Interpretador: .venv/bin/python
- Dependências registradas: 19
- Editor: Visual Studio Code

O ambiente Windows anterior utilizava Python 3.12.0.
O ambiente Ubuntu foi validado com Python 3.14.4.

### Problema identificado e solução

O VS Code estava utilizando o interpretador global
/usr/bin/python3 em vez do ambiente virtual.

A solução foi selecionar o interpretador .venv/bin/python
através da opção Python: Select Interpreter.

Resultado: nenhum erro ou aviso detectado.

### Testes realizados

    which python
    python --version
    python -m pip check
    python -m py_compile auditoria_churn.py

Resultados:

- Interpretador correto confirmado.
- Nenhum conflito de dependências.
- Sintaxe Python validada.
- Nenhum problema detectado no VS Code.

### Reprodução do ambiente

Utilizar preferencialmente Python 3.14.4.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m pip check
    python auditoria_churn.py

## 16. Arquivos para entrega

### Obrigatórios

| Arquivo | Descrição | Status |
|---|---|---|
| auditoria_churn.py | Código comentado | Concluído |
| matriz_auditoria.png | Matriz de confusão original | Concluído |
| conclusao.txt | Conclusão técnica | Concluído |

### Complementares

- churn_data.csv
- modelo_churn_v1.pkl
- requirements.txt
- README.md
- resultados/matriz_confusao.png
- resultados/curva_roc.png
- resultados/comparacao_threshold.png
- resultados/validacao_cruzada.log
- RELATORIO_TECNICO.md

### Matriz de auditoria

![Matriz de auditoria](matriz_auditoria.png)

## 17. Resultados finais

| Métrica | Threshold 50% | Threshold 35% |
|---|---:|---:|
| Acurácia | 77,83% | 78,67% |
| Recall de Churn | 61,90% | 78,10% |
| Precision de Churn | 71,04% | 66,67% |
| F1-score de Churn | 66,16% | 71,93% |
| ROC AUC | 0,8543 | 0,8543 |
| Verdadeiros positivos | 130 | 164 |
| Verdadeiros negativos | 337 | 308 |
| Falsos negativos | 80 | 46 |
| Falsos positivos | 53 | 82 |

O ajuste identificou mais 34 clientes que cancelaram,
reduzindo os falsos negativos em 42,50%.

Validação cruzada: cinco rodadas, ROC AUC médio de **0,8299**, desvio padrão de **0,0166**, mínimo de 0,8026 e máximo de 0,8511.

## 18. Conclusão final

Recomendamos manter o modelo Random Forest com o
Threshold ajustado de 50% para 35%, sem realizar
um novo treinamento neste momento.

A validação cruzada sugere boa estabilidade nos dados avaliados, com ROC AUC médio de 0,8299 e desvio padrão de 0,0166.

O aumento do Recall favorece a identificação dos
clientes com risco de cancelamento, apesar da
redução da precisão.

Antes da implantação em produção, recomendamos
validar o Threshold com dados independentes e
avaliar os custos das ações de retenção.

## 19. Checklist final

- [x] Código Python funcionando e comentado.
- [x] Auditoria do modelo concluída.
- [x] Métricas de desempenho avaliadas.
- [x] Validação cruzada estratificada executada.
- [x] Resultados das cinco rodadas registrados.
- [x] Média e desvio padrão calculados.
- [x] Integridade do CSV e PKL preservada.
- [x] Matriz de confusão gerada.
- [x] Curva ROC gerada.
- [x] Threshold ajustado e avaliado.
- [x] Gráficos comparativos gerados.
- [x] Arquivo matriz_auditoria.png criado.
- [x] Arquivo conclusao.txt criado.
- [x] Arquivo requirements.txt gerado.
- [x] Dependências validadas.
- [x] Interpretador do VS Code corrigido.
- [x] Sintaxe Python validada.
- [x] Documentação técnica atualizada.
- [x] Compactação dos arquivos para entrega (versão anterior).
- [ ] Atualizar o pacote de entrega com a validação cruzada.
- [ ] Validação independente para uso em produção.

---

Status acadêmico: requisitos obrigatórios concluídos.
