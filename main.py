import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import messagebox, ttk, filedialog
import alsaaudio
import wave
import os
import time
import threading
from rp_extract import rp_extract
from scipy.signal import resample, butter, filtfilt


def load_ssd_features(file_path):
    with open(file_path, 'r') as f:
        content = f.read().strip()
    values = [float(v) for v in content.split() if v.strip()]
    if len(values) != 400 * 168:
        raise ValueError("Número de features incorreto. Esperado 400 x 168 para SSD.")
    return np.array(values).reshape(400, 168)


def generate_labels():
    age_groups = ['criança'] * 100 + ['jovem'] * 100 + ['adulto'] * 100 + ['idoso'] * 100
    genders = (['male'] * 50 + ['female'] * 50) * 4
    return np.array(age_groups), np.array(genders)


def extract_ssd(audio_data, samplerate):
    if audio_data.ndim > 1:
        wavedata = np.mean(audio_data, axis=1)
    else:
        wavedata = audio_data

    min_samples = 262144  # ~5,94s a 44100 Hz
    if len(wavedata) < min_samples:
        raise ValueError(f"Dados insuficientes! Necessário {min_samples} amostras.")

    max_abs_value = np.max(np.abs(wavedata))
    wavedata = wavedata.astype(np.float32) / max_abs_value
    print(f"Áudio inicial normalizado - Max: {np.max(wavedata)}, Min: {np.min(wavedata)}")

    target_rate = 44100
    if samplerate != target_rate:
        num_samples = int(len(wavedata) * float(target_rate) / samplerate)
        wavedata = resample(wavedata, num_samples)
        samplerate = target_rate
        print(f"Reamostrado de {samplerate} Hz para {target_rate} Hz")

    nyquist = 0.5 * samplerate
    cutoff = 3400.0 / nyquist
    b, a = butter(4, cutoff, btype='low', analog=False)
    wavedata = filtfilt(b, a, wavedata)
    print(f"Áudio filtrado - Max: {np.max(wavedata)}, Min: {np.min(wavedata)}")

    features = rp_extract.rp_extract(
        wavedata,
        samplerate,
        extract_ssd=True,
        transform_db=True,
        transform_phon=True,
        transform_sone=True,
        fluctuation_strength_weighting=True,
        skip_leadin_fadeout=1,
        step_width=1
    )

    ssd_vector = features['ssd']
    if ssd_vector.ndim != 1 or len(ssd_vector) != 168:
        raise ValueError(f"Erro: Esperado vetor de 168 features, obtido {ssd_vector.shape}")

    ssd_vector = np.abs(ssd_vector) * 1.0
    print("🔍 SSD extraído:", ssd_vector[:20], "...")
    return ssd_vector


def gravar_audio(output_path, stop_event=None, status_label=None, device='default'):
    print(f"Iniciando gravação de áudio com dispositivo: {device}")
    if status_label:
        status_label.config(text="Gravando... Fale por pelo menos 6 segundos.")
    directory = os.path.dirname(output_path) or '.'
    if not os.access(directory, os.W_OK):
        print(f"Erro: Sem permissão de escrita no diretório {directory}")
        raise PermissionError(f"Sem permissão de escrita no diretório {directory}")

    inp = alsaaudio.PCM(alsaaudio.PCM_CAPTURE, alsaaudio.PCM_NONBLOCK, device=device, channels=1, rate=44100,
                        format=alsaaudio.PCM_FORMAT_S16_LE, periodsize=2048)

    frames = []
    total_samples = 0
    while not stop_event.is_set():
        l, data = inp.read()
        if l > 0:
            frames.append(data)
            total_samples += l * 2
            audio_samples = np.frombuffer(data, dtype=np.int16)
            print(f"Frames capturados: {len(frames)}, Total samples: {total_samples}, Max amplitude: {np.max(np.abs(audio_samples))}")
        time.sleep(0.01)

    inp.close()
    if frames:
        try:
            with wave.open(output_path, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(44100)
                wf.writeframes(b''.join(frames))
            abs_path = os.path.abspath(output_path)
            print(f"Áudio salvo em: {abs_path}")
            with wave.open(output_path, 'rb') as wf:
                audio_data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
                print(f"Áudio carregado com {len(audio_data)} amostras, Max amplitude: {np.max(np.abs(audio_data))}")
            if status_label:
                status_label.config(text="Gravação concluída!")
            return audio_data, 44100
        except Exception as e:
            print(f"Erro ao salvar o arquivo WAV: {str(e)}")
            raise
    else:
        raise ValueError("Nenhum áudio capturado!")


def processar_audio(window, genero, audio_data, samplerate, audio_path, start_button, stop_button):
    global svm_clf, scaler
    try:
        ssd_new = extract_ssd(audio_data, samplerate)
        ssd_new = np.array(ssd_new).reshape(1, -1)
        ssd_new_scaled = scaler.transform(ssd_new)
        predicted_prob = svm_clf.predict_proba(ssd_new_scaled)[0]
        max_prob_index = np.argmax(predicted_prob)
        predicted_age = svm_clf.classes_[max_prob_index]

        print(f"Probabilidades: {dict(zip(svm_clf.classes_, predicted_prob))}")
        print(f"Idade prevista para o áudio (gênero {genero}): {predicted_age}")

        messagebox.showinfo(
            "Resultado",
            f"Idade prevista: {predicted_age} (Gênero: {genero})\nArquivo processado: {os.path.abspath(audio_path)}"
        )

        if start_button and stop_button:
            start_button.config(state='normal')
            stop_button.config(state='disabled')

    except Exception as e:
        messagebox.showerror("Erro", f"Falha no processamento: {str(e)}")


def testar_ssd_manual(ssd_input, genero):
    global svm_clf, scaler
    try:
        values = [x for x in ssd_input if x.strip()]
        if not values:
            raise ValueError("Nenhum valor válido inserido!")
        if len(values) != 168:
            raise ValueError(f"Esperados 168 valores, mas recebeu {len(values)}.")
        ssd_array = np.array([float(x) for x in values if x.replace('.', '').replace('-', '').isdigit() or (
                    x.startswith('-') and x[1:].replace('.', '').isdigit())])
        if len(ssd_array) != 168:
            raise ValueError(
                f"Apenas {len(ssd_array)} valores numéricos válidos encontrados. Insira exatamente 168 números.")

        ssd_scaled = scaler.transform(ssd_array.reshape(1, -1))
        predicted_prob = svm_clf.predict_proba(ssd_scaled)[0]
        max_prob_index = np.argmax(predicted_prob)
        predicted_age = svm_clf.classes_[max_prob_index]
        print(f"SSD manual fornecido: {ssd_input}")
        print(f"Probabilidades: {dict(zip(svm_clf.classes_, predicted_prob))}")
        print(f"Idade prevista para o SSD manual (gênero {genero}): {predicted_age}")
        messagebox.showinfo("Resultado Manual", f"Idade prevista: {predicted_age} (Gênero: {genero})")
    except ValueError as ve:
        messagebox.showerror("Erro", f"Falha no teste manual: {str(ve)}")
    except Exception as e:
        messagebox.showerror("Erro", f"Falha no teste manual: {str(e)}")


def criar_janela_inicial():
    global root
    root = tk.Tk()
    root.geometry('1000x600')  # Janela mais larga
    root.configure(bg='#1E272E')
    root.bind('<Escape>', lambda e: root.destroy())
    root.update_idletasks()
    width = 1000
    height = 600
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')

    tk.Label(root, text="Classificador de Idade por Voz", font=('Helvetica Neue', 26, 'bold'),
             bg='#1E272E', fg='#48D1CC').pack(pady=40)

    gender_frame = tk.Frame(root, bg='#1E272E')
    gender_frame.pack(pady=30)

    tk.Button(gender_frame, text="👨 Masculino", font=('Helvetica Neue', 18),
              bg='#3498DB', fg='white', activebackground='#2980B9', activeforeground='white',
              relief='flat', borderwidth=0, width=20, height=3,
              command=lambda: abrir_janela_gravacao_ou_manual('male')).grid(row=0, column=0, padx=20, pady=20)
    tk.Button(gender_frame, text="👩 Feminino", font=('Helvetica Neue', 18),
              bg='#E91E63', fg='white', activebackground='#C0392B', activeforeground='white',
              relief='flat', borderwidth=0, width=20, height=3,
              command=lambda: abrir_janela_gravacao_ou_manual('female')).grid(row=0, column=1, padx=20, pady=20)

    tk.Button(root, text="⬅ Sair", font=('Helvetica Neue', 18),
              bg='#E74C3C', fg='white', activebackground='#C0392B', activeforeground='white',
              relief='flat', borderwidth=0, width=20, height=3,
              command=root.destroy).pack(pady=30)

    root.mainloop()


def abrir_janela_gravacao_ou_manual(genero):
    global root
    if 'root' in globals() and root.winfo_exists():
        root.withdraw()
    gravar_window = tk.Tk()
    gravar_window.geometry('1000x600')  # Janela mais larga
    gravar_window.configure(bg='#1E272E')
    gravar_window.bind('<Escape>', lambda e: gravar_window.destroy())
    gravar_window.update_idletasks()
    width = 1000
    height = 600
    x = (gravar_window.winfo_screenwidth() // 2) - (width // 2)
    y = (gravar_window.winfo_screenheight() // 2) - (height // 2)
    gravar_window.geometry(f'{width}x{height}+{x}+{y}')

    tk.Label(gravar_window, text="Escolha a Ação", font=('Helvetica Neue', 26, 'bold'),
             bg='#1E272E', fg='#48D1CC').pack(pady=40)

    option_frame = tk.Frame(gravar_window, bg='#1E272E')
    option_frame.pack(pady=30)

    tk.Button(option_frame, text="🎙 Gravar Áudio", font=('Helvetica Neue', 18),
              bg='#2ECC71', fg='white', activebackground='#27AE60', activeforeground='white',
              relief='flat', borderwidth=0, width=20, height=3,
              command=lambda: abrir_janela_gravacao(genero)).grid(row=0, column=0, padx=20, pady=20)

    tk.Button(option_frame, text="📋 Testar SSD Manual", font=('Helvetica Neue', 18),
              bg='#3498DB', fg='white', activebackground='#2980B9', activeforeground='white',
              relief='flat', borderwidth=0, width=20, height=3,
              command=lambda: abrir_janela_manual(genero)).grid(row=0, column=1, padx=20, pady=20)

    tk.Button(option_frame, text="📤 Upload Áudio", font=('Helvetica Neue', 18),
              bg='#9B59B6', fg='white', activebackground='#8E44AD', activeforeground='white',
              relief='flat', borderwidth=0, width=20, height=3,
              command=lambda: abrir_janela_upload_audio(genero)).grid(row=0, column=2, padx=20, pady=20)

    tk.Button(gravar_window, text="⬅ Voltar", font=('Helvetica Neue', 18),
              bg='#E74C3C', fg='white', activebackground='#C0392B', activeforeground='white',
              relief='flat', borderwidth=0, width=20, height=3,
              command=lambda: voltar_para_inicial(gravar_window)).pack(pady=30)

    gravar_window.mainloop()


def abrir_janela_manual(genero):
    global gravar_window
    if 'gravar_window' in globals() and gravar_window.winfo_exists():
        gravar_window.destroy()
    manual_window = tk.Tk()
    manual_window.geometry('1000x600')  # Janela mais larga
    manual_window.configure(bg='#1E272E')
    manual_window.bind('<Escape>', lambda e: manual_window.destroy())
    manual_window.update_idletasks()
    width = 1000
    height = 600
    x = (manual_window.winfo_screenwidth() // 2) - (width // 2)
    y = (manual_window.winfo_screenheight() // 2) - (height // 2)
    manual_window.geometry(f'{width}x{height}+{x}+{y}')

    tk.Label(manual_window, text="Insira os 168 valores do SSD (separados por espaço)", font=('Helvetica Neue', 18, 'bold'),
             bg='#1E272E', fg='#48D1CC').pack(pady=30)

    entry = tk.Text(manual_window, height=12, width=80, font=('Helvetica Neue', 12), bg='#34495E', fg='white', insertbackground='white')
    entry.pack(pady=30)

    tk.Button(manual_window, text="Testar", font=('Helvetica Neue', 18),
              bg='#2ECC71', fg='white', activebackground='#27AE60', activeforeground='white',
              relief='flat', borderwidth=0, width=20, height=3,
              command=lambda: testar_ssd_manual(entry.get("1.0", tk.END).strip().split(), genero)).pack(pady=30)

    tk.Button(manual_window, text="⬅ Voltar", font=('Helvetica Neue', 18),
              bg='#E74C3C', fg='white', activebackground='#C0392B', activeforeground='white',
              relief='flat', borderwidth=0, width=20, height=3,
              command=manual_window.destroy).pack(pady=30)

    manual_window.mainloop()


def abrir_janela_gravacao(genero):
    global gravar_window
    if 'gravar_window' in globals() and gravar_window.winfo_exists():
        gravar_window.destroy()
    gravar_window = tk.Tk()
    gravar_window.geometry('1000x600')  # Janela mais larga
    gravar_window.configure(bg='#1E272E')
    gravar_window.bind('<Escape>', lambda e: gravar_window.destroy())
    gravar_window.update_idletasks()
    width = 1000
    height = 600
    x = (gravar_window.winfo_screenwidth() // 2) - (width // 2)
    y = (gravar_window.winfo_screenheight() // 2) - (height // 2)
    gravar_window.geometry(f'{width}x{height}+{x}+{y}')

    tk.Label(gravar_window, text="Grave sua voz para análise", font=('Helvetica Neue', 26, 'bold'),
             bg='#1E272E', fg='#48D1CC').pack(pady=40)

    status_label = tk.Label(gravar_window, text="Aguardando gravação...", font=('Helvetica Neue', 16),
                            bg='#1E272E', fg='#FFFFFF')
    status_label.pack(pady=30)

    button_frame = tk.Frame(gravar_window, bg='#1E272E')
    button_frame.pack(pady=30)

    start_button = tk.Button(button_frame, text="▶ Iniciar", font=('Helvetica Neue', 18),
                             bg='#2ECC71', fg='white', activebackground='#27AE60', activeforeground='white',
                             relief='flat', borderwidth=0, width=15, height=3,
                             command=lambda: start_recording(gravar_window, genero, status_label, start_button,
                                                             stop_button, 'default'))
    start_button.grid(row=0, column=0, padx=20, pady=20)

    stop_button = tk.Button(button_frame, text="⏹ Parar", font=('Helvetica Neue', 18),
                            bg='#E74C3C', fg='white', activebackground='#C0392B', activeforeground='white',
                            relief='flat', borderwidth=0, width=15, height=3,
                            command=lambda: stop_recording(stop_event), state='disabled')
    stop_button.grid(row=0, column=1, padx=20, pady=20)

    tk.Button(gravar_window, text="⬅ Voltar", font=('Helvetica Neue', 18),
              bg='#E74C3C', fg='white', activebackground='#C0392B', activeforeground='white',
              relief='flat', borderwidth=0, width=20, height=3,
              command=gravar_window.destroy).pack(pady=30)

    gravar_window.mainloop()


def abrir_janela_upload_audio(genero):
    global gravar_window
    if 'gravar_window' in globals() and gravar_window.winfo_exists():
        gravar_window.destroy()
    upload_window = tk.Tk()
    upload_window.geometry('1000x600')  # Janela mais larga
    upload_window.configure(bg='#1E272E')
    upload_window.bind('<Escape>', lambda e: upload_window.destroy())
    upload_window.update_idletasks()
    width = 1000
    height = 600
    x = (upload_window.winfo_screenwidth() // 2) - (width // 2)
    y = (upload_window.winfo_screenheight() // 2) - (height // 2)
    upload_window.geometry(f'{width}x{height}+{x}+{y}')

    tk.Label(upload_window, text="Selecione um arquivo de áudio", font=('Helvetica Neue', 26, 'bold'),
             bg='#1E272E', fg='#48D1CC').pack(pady=40)

    def selecionar_arquivo():
        file_path = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav")])
        if file_path:
            try:
                with wave.open(file_path, 'rb') as wf:
                    audio_data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
                    samplerate = wf.getframerate()
                    processar_audio(upload_window, genero, audio_data, samplerate, file_path, None, None)
            except Exception as e:
                messagebox.showerror("Erro", f"Falha ao processar o arquivo: {str(e)}")

    tk.Button(upload_window, text="📂 Selecionar Arquivo", font=('Helvetica Neue', 18),
              bg='#9B59B6', fg='white', activebackground='#8E44AD', activeforeground='white',
              relief='flat', borderwidth=0, width=20, height=3,
              command=selecionar_arquivo).pack(pady=30)

    tk.Button(upload_window, text="⬅ Voltar", font=('Helvetica Neue', 18),
              bg='#E74C3C', fg='white', activebackground='#C0392B', activeforeground='white',
              relief='flat', borderwidth=0, width=20, height=3,
              command=upload_window.destroy).pack(pady=30)

    upload_window.mainloop()


def start_recording(window, genero, status_label, start_button, stop_button, device):
    global recording_thread, stop_event
    stop_event = threading.Event()
    audio_path = os.path.join(os.path.expanduser('~/audio'), 'teste.wav')

    def record():
        try:
            audio_data, samplerate = gravar_audio(audio_path, stop_event=stop_event, status_label=status_label,
                                                  device=device)
            window.after(0, lambda: processar_audio(window, genero, audio_data, samplerate, audio_path, start_button,
                                                    stop_button))
        except Exception as e:
            messagebox.showerror("Erro", f"Falha na gravação: {str(e)}")
            window.destroy()

    recording_thread = threading.Thread(target=record)
    recording_thread.start()
    start_button.config(state='disabled')
    stop_button.config(state='normal')


def stop_recording(stop_event):
    if stop_event:
        stop_event.set()


def voltar_para_inicial(current_window):
    global root
    current_window.destroy()
    if 'root' in globals() and not root.winfo_exists():
        root = tk.Tk()
        root.geometry('1000x600')  # Janela mais larga
        root.configure(bg='#1E272E')
        root.bind('<Escape>', lambda e: root.destroy())
        root.update_idletasks()
        width = 1000
        height = 600
        x = (root.winfo_screenwidth() // 2) - (width // 2)
        y = (root.winfo_screenheight() // 2) - (height // 2)
        root.geometry(f'{width}x{height}+{x}+{y}')

        tk.Label(root, text="Classificador de Idade por Voz", font=('Helvetica Neue', 26, 'bold'),
                 bg='#1E272E', fg='#48D1CC').pack(pady=40)

        gender_frame = tk.Frame(root, bg='#1E272E')
        gender_frame.pack(pady=30)

        tk.Button(gender_frame, text="👨 Masculino", font=('Helvetica Neue', 18),
                  bg='#3498DB', fg='white', activebackground='#2980B9', activeforeground='white',
                  relief='flat', borderwidth=0, width=20, height=3,
                  command=lambda: abrir_janela_gravacao_ou_manual('male')).grid(row=0, column=0, padx=20, pady=20)
        tk.Button(gender_frame, text="👩 Feminino", font=('Helvetica Neue', 18),
                  bg='#E91E63', fg='white', activebackground='#C0392B', activeforeground='white',
                  relief='flat', borderwidth=0, width=20, height=3,
                  command=lambda: abrir_janela_gravacao_ou_manual('female')).grid(row=0, column=1, padx=20, pady=20)

        tk.Button(root, text="⬅ Sair", font=('Helvetica Neue', 18),
                  bg='#E74C3C', fg='white', activebackground='#C0392B', activeforeground='white',
                  relief='flat', borderwidth=0, width=20, height=3,
                  command=root.destroy).pack(pady=30)

        root.mainloop()
    else:
        root.deiconify()


ssd_file = 'ssd.txt'
X = load_ssd_features(ssd_file)
y_age, _ = generate_labels()

X_train, X_test, y_train, y_test = train_test_split(X, y_age, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

svm_clf = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)
svm_clf.fit(X_train_scaled, y_train)

y_pred = svm_clf.predict(X_test_scaled)
print("Treinamento concluído. Relatório de Classificação:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['criança', 'jovem', 'adulto', 'idoso'],
            yticklabels=['criança', 'jovem', 'adulto', 'idoso'])
plt.title('Matriz de Confusão')
plt.ylabel('Verdadeiro')
plt.xlabel('Previsto')
plt.savefig('matriz_confusao.png')
plt.close()

criar_janela_inicial()