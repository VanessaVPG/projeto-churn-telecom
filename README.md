# Churn — Pipeline Preditivo de Evasão de Clientes (Telecom)

## Sobre o Projeto
Este projeto foi desenvolvido como atividade avaliativa de recuperação do Módulo 1 de Desenvolvimento de IA para Análise Preditiva. O objetivo do sistema é estruturar um pipeline completo de Ciência de Dados em Python para prever clientes com alto risco de cancelamento de contrato (`cancelou = 1` para evasão/churn e `cancelou = 0` para cliente ativo), permitindo que a equipe de marketing da operadora aja de forma preventiva na retenção.

## Tecnologias e Bibliotecas Utilizadas
- **Python 3** e **Jupyter Notebook**
- **Pandas** e **NumPy:** leitura, limpeza, análise descritiva e manipulação dos dados
- **Matplotlib** e **Seaborn:** criação dos gráficos da análise exploratória, boxplots e comparativo final
- **Scikit-Learn:** divisão estratificada de treino/teste, escalonamento (`StandardScaler`), modelos `KNeighborsClassifier` (KNN) e `DecisionTreeClassifier` (Árvore de Decisão) e cálculo de acurácia
- **Imbalanced-Learn (`imblearn`):** balanceamento da classe minoritária nos dados de treino usando `SMOTE`

## Arquitetura e Etapas do Pipeline
```text
[Dados Brutos CSV]
   └──► Fase 1 (EDA): dimensões, .describe(), distribuição de churn, histogramas e correlação de Pearson
   └──► Fase 2 (Data Prep): remoção de 25 duplicadas, boxplots de outliers e imputação pela mediana
   └──► Fase 3 (Feature Engineering): criação da coluna gasto_medio_mensal (tratando meses_contrato == 0)
   └──► Fase 4 (Split e Balanceamento): remoção de id_cliente, One-Hot Encoding, split 80/20 (stratify=y) e SMOTE no treino
   └──► Fase 5 (Escalonamento): StandardScaler apenas nas contínuas do KNN (fit_transform no treino / transform no teste)
   └──► Fase 6 (Ajuste de Parâmetros): variação de K (KNN) e max_depth (Árvore) para combater overfitting
   └──► Fase 7 (Veredito Final): avaliação na base de teste e escolha do modelo campeão
```

### Resumo das Fases no Notebook
1. **Fase 1 (EDA):** Inspeção das `7.068` linhas e `21` colunas, tipos de dados, `.describe()` e plotagem de 3 gráficos analíticos (comprovando o desbalanceamento de `73,51%` ativos contra `26,49%` churn, forte assimetria em `valor_mensal` e correlação de `0,83` entre `meses_contrato` e `valor_total`).
2. **Fase 2 (Data Prep):** Identificação e remoção de `25` registros duplicados (restando `7.043` clientes únicos), análise de outliers via boxplots (revelando `11` valores extremos em `valor_mensal` chegando a `921,40`) e imputação dos nulos pela mediana.
3. **Fase 3 (Feature Engineering):** Criação da coluna `gasto_medio_mensal = valor_total / meses_contrato`, tratando os `11` registros com `meses_contrato == 0` para evitar divisão por zero (`inf`/`NaN`).
4. **Fase 4 (Divisão e Balanceamento):** Exclusão de `id_cliente`, codificação das colunas categóricas com `pd.get_dummies`, split 80/20 estratificado (`5.634` treino / `1.409` teste) e aplicação de `SMOTE` exclusivamente no treino (`4.139` por classe).
5. **Fase 5 (Escalonamento):** Aplicação do `StandardScaler` somente nas quatro variáveis contínuas para o KNN (`fit_transform` no treino e `transform` no teste), mantendo a Árvore de Decisão sem escalonamento por ser imune à escala.
6. **Fase 6 (Ajuste de Parâmetros):** Testes variando `K` no KNN (`3, 5, 7, 9, 11`) e `max_depth` na Árvore (`3, 5, 7, 10, None`), evidenciando o *overfitting* em `max_depth = None` e a estabilidade obtida com a poda.
7. **Fase 7 (Veredito Final):** Comparativo de acurácia na base de teste independente e recomendação da Árvore de Decisão podada.

## Resultados Obtidos na Base de Teste (20%)
| Modelo | Configuração Selecionada | Acurácia no Treino | Acurácia no Teste |
| :--- | :--- | :---: | :---: |
| **Árvore de Decisão (Recomendado)** | `max_depth = 5` | 80,41% | **74,66%** |
| **KNN** | `n_neighbors = 3` | 89,28% | 74,10% |

## Estrutura do Repositório
```text
├── data/
│   └── dataset_recuperacao_telecom.csv
├── notebooks/
│   └── pipeline_churn_telecom.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```

## Como Executar o Projeto
1. Clone este repositório na sua máquina:
   ```bash
   git clone https://github.com/VanessaVPG/projeto-churn-telecom.git
   cd projeto-churn-telecom
   ```
2. Crie e ative um ambiente virtual Python:
   ```bash
   python -m venv .venv
   # Windows (Git Bash):
   source .venv/Scripts/activate
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```
3. Instale as bibliotecas listadas no `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```
4. Abra o arquivo `notebooks/pipeline_churn_telecom.ipynb` no VS Code ou Jupyter Notebook e clique em **Run All** (todos os caminhos de leitura dos dados são relativos à pasta `data/`).

## Melhorias Futuras
- Avaliar métricas focadas em evasão de clientes, como **Recall**, **Precision**, **F1-Score**, **ROC-AUC** e **Matriz de Confusão**, já que não identificar um cliente prestes a cancelar (Falso Negativo) representa perda direta de receita recorrente.
- Testar modelos de *Ensemble* como **Random Forest**, **XGBoost** e **LightGBM** com validação cruzada estratificada (*StratifiedKFold*).
- Aplicar tratamento específico nos outliers extremos de `valor_mensal` (como *capping* pelo percentil 99 ou validação de erro de digitação junto ao setor de faturamento).