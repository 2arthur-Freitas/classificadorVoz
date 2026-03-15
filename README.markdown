# Classificador de Idade por Voz

## Descrição

Este projeto foi apresentado na UNESPAR, durante a Mostra de Profissões 2025 do curso Ciência da Computação, para estudantes do ensino médio, onde a teoria foi explicada de forma simplificada e a execução prática foi realizada com a participação dos estudantes. Este projeto utiliza inteligência artificial para prever a faixa etária de uma pessoa (criança, jovem, adulto ou idoso) com base na análise de áudio da voz, considerando o gênero (masculino ou feminino). O programa oferece três formas de interação: gravação de áudio em tempo real, upload de arquivos WAV ou inserção manual de features SSD (Spectral Shape Descriptors). 

## Funcionamento

### Processamento de Áudio
1. **Normalização**: O áudio é ajustado para uma escala de -1 a 1, padronizando o volume.
2. **Reamostragem**: O áudio é convertido para 44100 Hz, uniformizando a taxa de amostragem.
3. **Filtro Passa-Baixa**: Frequências acima de 3400 Hz são removidas, preservando os tons relevantes da voz humana.
4. **Extração de SSD**: A biblioteca `rp_extract` converte o áudio em 168 números SSD, representando características como tom e textura. Parâmetros utilizados: `transform_db=True`, `transform_phon=True`, `transform_sone=True`, `fluctuation_strength_weighting=True`, `skip_leadin_fadeout=1`.
5. **Requisito Mínimo**: O áudio deve conter pelo menos 262144 amostras (aproximadamente 6 segundos a 44100 Hz).

### Inteligência Artificial
- **Modelo**: Um modelo SVM (Support Vector Machine) da biblioteca `scikit-learn` é usado para classificar as faixas etárias.
- **Configuração**: Kernel `rbf`, `C=1.0`, `gamma='scale'`, `probability=True` para estimar probabilidades por classe.
- **Treinamento**: O modelo é treinado com 400 amostras de vozes (100 por faixa etária) do arquivo `ssd.txt`, com 80% para treino e 20% para teste.
- **Padronização**: Os dados SSD são normalizados com `StandardScaler` para consistência.
- **Avaliação**: Uma matriz de confusão é gerada e salva como `matriz_confusao.png`, exibindo os acertos e erros do modelo.

![Matriz de Confusão](matriz_confusao.png)

## Interface
- **Janelas**: Cinco janelas (inicial, seleção de ação, gravação, upload e teste manual) com tamanho 1000x600 pixels, centralizadas na tela.
- **Funcionalidades**:
  - **Janela Inicial**: Seleção de gênero (masculino ou feminino).
  - **Seleção de Ação**: Opções para gravar áudio, fazer upload de WAV ou testar SSD manualmente.
  - **Gravação**: Botões para iniciar e parar a gravação.
  - **Upload**: Seleção de arquivos WAV.
  - **Teste Manual**: Campo para inserir 168 valores SSD.

![Janela Inicial](screenshots/interface_inicial.png)  
![Janela de Gravação](screenshots/janela_gravacao.png)  
![Janela de Upload](screenshots/janela_upload.png)

## Pré-requisitos
- Sistema operacional testado: Ubuntu 24.04 LTS.
- Python 3.6 ou superior.
- Bibliotecas: `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `tk`, `alsaaudio`, `rp_extract`, `scipy`.
- Arquivo `ssd.txt` com 400 amostras SSD (100 por faixa etária).

## Instalação
1. Instale o Python: [python.org](https://www.python.org/downloads/).
2. Instale as bibliotecas:
   ```bash
   pip install numpy scikit-learn matplotlib seaborn tk alsaaudio rp_extract scipy
   ```
3. Coloque o arquivo `ssd.txt` na mesma pasta do script.

## Uso
1. Clone o repositório.
2. Execute o programa:
   ```bash
   python main.py
   ```
3. Na interface:
   - Escolha o gênero (masculino ou feminino).
   - Selecione gravar áudio, fazer upload de WAV ou testar SSD manualmente.
   - Siga as instruções na tela para gravar, enviar ou inserir dados.
   - O resultado com a faixa etária prevista será exibido em um pop-up.

## Referências
- Paulino, M. A. et al. A Brazilian Speech Database. In: Tools with Artificial Intelligence (ICTAI), 2018 IEEE 30th International Conference on. IEEE, 2018.
- [Brazilian Speech Database](https://sites.google.com/view/brsduem/)
- [RP_Extract](https://github.com/tuwien-musicir/rp_extract)

## Licença
Licença MIT. O código é de código aberto e pode ser usado, modificado e compartilhado livremente.