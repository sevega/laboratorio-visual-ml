' ==============================================================================
' DETENER LABORATORIO VISUAL DE MACHINE LEARNING (PORTABLE Y SIN CONSOLA)
' ==============================================================================
' Detiene unicamente el proceso de Streamlit que ejecuta esta aplicacion (app.py)
' sin afectar otros programas de Python que tengas abiertos.
' ==============================================================================

Option Explicit

Dim fso, shell, wmi, procesos, proc
Dim carpetaScript, carpetaProyecto, rutaAppLower, cmdLine, detenidos

Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

carpetaScript = fso.GetParentFolderName(WScript.ScriptFullName)
If fso.FileExists(carpetaScript & "\app.py") Then
    carpetaProyecto = carpetaScript
Else
    carpetaProyecto = shell.ExpandEnvironmentStrings("%USERPROFILE%") & "\.gemini\antigravity\scratch\ml-visual-app"
End If
rutaAppLower = LCase(carpetaProyecto & "\app.py")

Set wmi = GetObject("winmgmts:\\.\root\cimv2")
Set procesos = wmi.ExecQuery( _
    "SELECT ProcessId, CommandLine FROM Win32_Process " & _
    "WHERE Name = 'python.exe' OR Name = 'pythonw.exe' OR Name = 'streamlit.exe'" _
)

detenidos = 0

For Each proc In procesos
    If Not IsNull(proc.CommandLine) Then
        cmdLine = LCase(proc.CommandLine)
        If InStr(cmdLine, "streamlit") > 0 And (InStr(cmdLine, rutaAppLower) > 0 Or InStr(cmdLine, "ml-visual-app") > 0) Then
            proc.Terminate()
            detenidos = detenidos + 1
        End If
    End If
Next

If detenidos > 0 Then
    MsgBox "El Laboratorio Visual de Machine Learning se detuvo correctamente.", _
           vbInformation, "Laboratorio Visual de ML"
Else
    MsgBox "El servicio no estaba en ejecuci" & Chr(243) & "n.", _
           vbInformation, "Laboratorio Visual de ML"
End If

WScript.Quit 0
