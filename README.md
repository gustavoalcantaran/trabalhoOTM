# Trabalho Prático — Otimização 1 (CEFET-MG)

**Disciplina:** Otimização 1 — Departamento de Computação (DECOM), CEFET-MG, Campus II  
**Professor:** Flávio Vinícius Cruzeiro Martins  
**Autores:**
- **Marcelo Faria Moreira** (Matrícula: `20223007135`)
- **Gustavo Alcântara do Nascimento** (Matrícula: `20233007587`)

**Tema:** Posicionamento e Cobertura em Redes de Sensores Sem Fio (RSSF)

---

## Estrutura do Repositório

```text
trabalhoOTM/
├── README.md                          # Documentação geral e instruções de execução
├── docs/
│   └── Trabalho_Prático.pdf           # Enunciado oficial do trabalho prático
├── codigo/
│   └── experimento_rssf.py            # Modelo PLI (PuLP/CBC), meta-heurística GRASP, métricas e gráficos
├── resultados/
│   ├── ambiente.json                  # Especificações reais de hardware e software da máquina
│   ├── resultados_experimentos.csv    # Tabela completa com métricas do solver CBC e do GRASP
│   ├── grafico_tempo.png              # Comparativo de tempo de execução (escala logarítmica)
│   ├── grafico_gap.png                # GAP percentual do GRASP vs. PLI e GAP de relaxação linear
│   ├── grafico_comparativo.png        # Gráfico combinado (tempo + GAP)
│   ├── grafico_topologia.png          # Ilustração da topologia PLI vs. GRASP (N = 80)
│   └── logs/
│       └── cbc_rssf_*.txt             # Logs brutos do solver CBC por instância
├── artigo/
│   ├── artigo_rssf.tex                # Fonte LaTeX do artigo completo (padrão SBC)
│   ├── artigo_rssf.pdf                # Artigo final compilado (>= 10 páginas)
│   ├── sbc-template.sty               # Estilo oficial SBC
│   ├── sbc.bst                        # Estilo bibliográfico SBC
│   └── sbc-template.bib               # Referências bibliográficas verificadas (BibTeX)
└── modelosparapublicaodeartigos/      # Arquivos originais do template SBC fornecidos na disciplina
```

---

## Sobre o Problema e Abordagens

O trabalho aborda o **Problema de Posicionamento, Cobertura e Conectividade em Redes de Sensores Sem Fio (RSSF)**, cujo objetivo é selecionar um subconjunto de pontos para instalação de sensores minimizando o custo total, sujeito a:

1. **Cobertura total ($1$-cobertura):** todos os $N$ pontos-alvo da região monitorada devem estar dentro do raio de sensoriamento ($R_s = 18{,}0\text{ m}$) de pelo menos um sensor ativo.
2. **Conectividade multi-salto até o *sink*:** todos os sensores ativos devem conseguir encaminhar seus dados, diretamente ou por múltiplos saltos ($R_c = 25{,}0\text{ m}$), até a estação-base (*sink*) localizada no centro da região.

Duas abordagens são implementadas e comparadas em [`codigo/experimento_rssf.py`](codigo/experimento_rssf.py):

- **Modelo Exato (PLI):** formulação de Programação Linear Inteira Mista baseada em conservação de fluxo de *commodity* única (inspirada em Nakamura et al., 2005 e Fonseca et al., SBPO 2022), modelada em `PuLP` e resolvida com o solver `CBC` com limite de **60 minutos (3600 s)** por instância, extraindo tempo, iterações simplex, nós *branch-and-bound*, *gap* de relaxação linear e *gap* final.
- **Meta-heurística GRASP:** algoritmo construtivo guloso aleatorizado com Lista Restrita de Candidatos ($\alpha = 0{,}3$), reparo de conectividade por caminhos mínimos de custo mínimo (Dijkstra multi-origem) e busca local de remoção de redundâncias preservando cobertura e conectividade (30 iterações por instância).

---

## Como Executar os Experimentos

### 1. Instalar dependências Python
```bash
pip install pulp numpy matplotlib
```

### 2. Executar a bateria completa de testes
```bash
python3 codigo/experimento_rssf.py
```

Os resultados (`.csv`, logs do CBC em `resultados/logs/`, especificações do ambiente em `resultados/ambiente.json` e figuras em alta resolução `.png`) são gravados automaticamente na pasta `resultados/`.

---

## Como Compilar o Artigo em LaTeX

A partir da raiz do projeto:

```bash
cd artigo
pdflatex artigo_rssf.tex
bibtex artigo_rssf
pdflatex artigo_rssf.tex
pdflatex artigo_rssf.tex
```

O PDF final será gerado em `artigo/artigo_rssf.pdf`.
