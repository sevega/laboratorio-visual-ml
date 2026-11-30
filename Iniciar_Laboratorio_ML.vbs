' ==============================================================================
' INICIAR LABORATORIO VISUAL DE MACHINE LEARNING (PORTABLE Y SIN CONSOLA)
' ==============================================================================
' Funciona tanto dentro de la carpeta del proyecto (para compartir por ZIP o
' GitHub) como copiado directamente al Escritorio.
' Al hacer doble clic:
'   1. Detecta automaticamente la carpeta donde vive app.py.
'   2. Si el servicio ya esta activo en el puerto 8501, solo abre el navegador.
'   3. Si no, inicia Streamlit en segundo plano sin ventana negra y abre la web.
' ==============================================================================

Option Explicit

Dim fso, shell
Dim carpetaScript, carpetaProyecto, archivoApp, archivoLog, puerto, urlApp, urlHealth
Dim pythonExe, comando, intentos, listo

Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

' 1. Detectar ubicacion de app.py: primero junto a este script (modo portable),
'    y si se copio al Escritorio, en la ruta del proyecto del usuario.
carpetaScript = fso.GetParentFolderName(WScript.ScriptFullName)
If fso.FileExists(carpetaScript & "\app.py") Then
    carpetaProyecto = carpetaScript
Else
    carpetaProyecto = shell.ExpandEnvironmentStrings("%USERPROFILE%") & "\.gemini\antigravity\scratch\ml-visual-app"
End If

archivoApp = carpetaProyecto & "\app.py"
archivoLog = carpetaProyecto & "\streamlit_servicio.log"
puerto = "8501"
urlApp = "http://localhost:" & puerto
urlHealth = urlApp & "/_stcore/health"

' Verificar que app.py exista
If Not fso.FileExists(archivoApp) Then
    MsgBox "No se encontr" & Chr(243) & " el archivo app.py en:" & vbCrLf & archivoApp & vbCrLf & vbCrLf & _
           "Aseg" & Chr(250) & "rate de mantener este archivo en la misma carpeta que app.py.", _
           vbCritical, "Laboratorio Visual de ML"
    WScript.Quit 1
End If

' Si el servicio ya estaba ejecutandose, solo abrimos el navegador
If ServicioActivo(urlHealth) Then
    shell.Run urlApp, 1, False
    WScript.Quit 0
End If

' Elegir ejecutable de Python: primero .venv local, luego Python en PATH
If fso.FileExists(carpetaProyecto & "\.venv\Scripts\python.exe") Then
    pythonExe = carpetaProyecto & "\.venv\Scripts\python.exe"
Else
    pythonExe = "python"
End If

' Establecer directorio de trabajo y lanzar Streamlit completamente oculto (0 = SW_HIDE)
shell.CurrentDirectory = carpetaProyecto
comando = "cmd.exe /c """"" & pythonExe & """ -m streamlit run """ & archivoApp & _
          """ --server.port " & puerto & " --server.headless true --browser.gatherUsageStats false > """ & _
          archivoLog & """ 2>&1"""

shell.Run comando, 0, False

' Esperar silenciosamente (hasta 20 segundos) a que Streamlit este listo
listo = False
For intentos = 1 To 40
    WScript.Sleep 500
    If ServicioActivo(urlHealth) Then
        listo = True
        Exit For
    End If
Next

If listo Then
    ' Abrir la aplicacion en el navegador predeterminado
    shell.Run urlApp, 1, False
Else
    MsgBox "El servicio tard" & Chr(243) & " demasiado en responder o falta instalar dependencias." & vbCrLf & vbCrLf & _
           "1. Ejecuta primero Instalar_Dependencias.bat (una sola vez)." & vbCrLf & _
           "2. Si persiste, revisa el registro en:" & vbCrLf & archivoLog, _
           vbExclamation, "Laboratorio Visual de ML"
End If

WScript.Quit 0

' ------------------------------------------------------------------------------
' Comprueba mediante una peticion HTTP rapida si Streamlit ya responde
' ------------------------------------------------------------------------------
Function ServicioActivo(url)
    On Error Resume Next
    Dim http
    ServicioActivo = False
    Set http = CreateObject("MSXML2.ServerXMLHTTP.6.0")
    If Err.Number <> 0 Then
        Err.Clear
        Set http = CreateObject("WinHttp.WinHttpRequest.5.1")
    End If
    If Err.Number <> 0 Then
        Err.Clear
        Exit Function
    End If

    http.setTimeouts 500, 500, 500, 1000
    http.Open "GET", url, False
    http.Send

    If Err.Number = 0 Then
        If http.Status = 200 Then
            ServicioActivo = True
        End If
    End If
    Err.Clear
    On Error GoTo 0
End Function
