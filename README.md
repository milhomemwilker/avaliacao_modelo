# Avaliação de Modelo de Machine Learning — Churn

**Curso:** Inteligência Artificial Generativa  
**Atividade:** Avaliação de Modelos  
**Aluno:** Wilker Milhomem

## 1. Objetivo da atividade

Nesta atividade, avaliei um modelo de Machine Learning desenvolvido para prever o cancelamento de clientes (Churn) de uma operadora de telecomunicações.

Meu objetivo foi verificar o desempenho do modelo, identificar seus principais erros e analisar possíveis melhorias antes de utilizá-lo novamente.

Utilizei Python, Scikit-learn, Pandas, Matplotlib e Seaborn.

## 2. Base de dados e modelo utilizado

A base possui 3.000 clientes, com informações sobre tempo de contrato, valor mensal, reclamações, satisfação e chamados de suporte.

- Treinamento (80%): 2.400 clientes.
- Teste (20%): 600 clientes.

O modelo Random Forest já havia sido treinado. Nesta atividade, avaliei seu desempenho sem modificar o modelo salvo.

## 3. Avaliação do modelo

- **Acurácia:** porcentagem geral de previsões corretas.
- **Precisão:** entre os clientes sinalizados, quantos realmente cancelaram.
- **Recall:** entre os clientes que cancelaram, quantos foram identificados.
- **F1-score:** equilíbrio entre precisão e recall.
- **ROC AUC:** capacidade de diferenciar clientes que cancelam daqueles que permanecem.

| Métrica | Resultado |
|---|---:|
| Acurácia | 77,83% |
| Precisão (Churn) | 71,04% |
| Recall (Churn) | 61,90% |
| F1-score (Churn) | 66,16% |
| ROC AUC | 0,8543 |

Mesmo com acurácia de 77,83%, o modelo identificou apenas 61,90% dos cancelamentos. Como 65% dos clientes permaneceram, prever sempre permanência já daria 65% de acurácia, sem identificar nenhum cancelamento.

## 4. Validação cruzada

Realizei a validação cruzada estratificada em cinco rodadas,
utilizando `StratifiedKFold` e `cross_val_score`, com ROC AUC
como métrica de avaliação.

Utilizei somente os 2.400 registros de treinamento,
preservando os 600 registros destinados ao teste final.
Em cada rodada, 1.920 registros foram utilizados para
treinamento e 480 para validação.

| Rodada | ROC AUC |
|---|---:|
| 1 | 0,8237 |
| 2 | 0,8301 |
| 3 | 0,8026 |
| 4 | 0,8418 |
| 5 | 0,8511 |
| **Média** | **0,8299** |
| **Desvio padrão** | **0,0166** |

Observei que os resultados foram próximos entre as rodadas, indicando
boa estabilidade do modelo nos dados avaliados.

A validação cruzada realizou treinamentos temporários,
sem modificar o modelo original salvo no arquivo PKL.

## 5. Matriz de confusão

| Resultado | Quantidade |
|---|---:|
| Verdadeiros negativos | 337 |
| Verdadeiros positivos | 130 |
| Falsos positivos | 53 |
| Falsos negativos | 80 |

![Matriz de confusão](matriz_auditoria.png)

Identifiquei como principal problema os 80 falsos negativos: clientes que cancelaram, mas não foram identificados. Isso representa oportunidades perdidas de tentar reter esses clientes.

## 6. Ajuste do Threshold

O threshold é o limite de probabilidade utilizado para classificar um cliente como possível cancelamento. Testei a redução de 50% para 35%.

| Indicador | 50% | 35% |
|---|---:|---:|
| Acurácia | 77,83% | 78,67% |
| Recall | 61,90% | 78,10% |
| Precisão | 71,04% | 66,67% |
| Cancelamentos identificados | 130 | 164 |
| Cancelamentos não identificados | 80 | 46 |
| Falsos positivos | 53 | 82 |

![Comparação dos thresholds](resultados/comparacao_threshold.png)

Com o limite de 35%, identifiquei 34 cancelamentos adicionais e reduzi os falsos negativos em 42,50%. Em contrapartida, tive 29 falsos positivos adicionais.

## 7. Conclusão

Aprendi que um modelo não deve ser avaliado apenas pela quantidade de acertos, mas também pelos tipos de erros que comete.

A validação cruzada apresentou média ROC AUC de 0,8299
e desvio padrão de 0,0166, indicando boa estabilidade
nos dados avaliados.

Minha recomendação é manter o Random Forest com o threshold
ajustado para 35%, como candidato a novos testes, sem
realizar um novo treinamento neste momento.

Antes de utilizá-lo em produção, recomendo validar
o ajuste com dados independentes e avaliar os custos
das ações de retenção.

## 8. Arquivos do projeto

| Arquivo | Finalidade |
|---|---|
| auditoria_churn.py | Código Python comentado |
| matriz_auditoria.png | Matriz de confusão |
| conclusao.txt | Conclusão da atividade |
| churn_data.csv | Base de dados |
| modelo_churn_v1.pkl | Modelo treinado |
| requirements.txt | Dependências |
| [validacao_cruzada.log](resultados/validacao_cruzada.log) | Registro da execução da auditoria |
| [RELATORIO_TECNICO.md](RELATORIO_TECNICO.md) | Histórico e documentação técnica completa |

## 9. Como executar

Com o ambiente virtual ativo e as dependências instaladas:

```bash
python -m pip install -r requirements.txt
python auditoria_churn.py
```

Consulte o [relatório técnico](RELATORIO_TECNICO.md) para detalhes de configuração e reprodução do ambiente.

## 10. Documentação oficial

- [Scikit-learn](https://scikit-learn.org/stable/)
- [Matplotlib](https://matplotlib.org/stable/)
- [Seaborn](https://seaborn.pydata.org/)

---

Projeto desenvolvido para fins educacionais, como parte da atividade de Avaliação de Modelos de Machine Learning.
