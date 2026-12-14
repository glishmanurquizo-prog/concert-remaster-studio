Option Explicit
' Concert Remaster Studio v2.0 - Lanzador Silencioso de Escritorio Windows
' Arranca FastAPI en segundo plano con pythonw.exe (cero ventana negra),
' abre Edge/Chrome --app=http://127.0.0.1:8765, escribe logs en data\studio_launcher.log
' y cierra el backend automaticamente al cerrar la ventana de la aplicacion.

Dim fso, shell, rootDir, dataDir, logFile, pythonwExe, pythonExe, runnerExe, cmd

Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

rootDir = fso.GetParentFolderName(WScript.ScriptFullName)
dataDir = rootDir & "\data"
logFile = dataDir & "\studio_launcher.log"
pythonwExe = rootDir & "\.venv\Scripts\pythonw.exe"
pythonExe = rootDir & "\.venv\Scripts\python.exe"

If Not fso.FolderExists(dataDir) Then
    fso.CreateFolder(dataDir)
End If

If fso.FileExists(pythonwExe) Then
    runnerExe = pythonwExe
ElseIf fso.FileExists(pythonExe) Then
    runnerExe = pythonExe
Else
    MsgBox "No se encontro el entorno virtual .venv en:" & vbCrLf & rootDir & vbCrLf & vbCrLf & _
           "Ejecute una sola vez: uv sync --python 3.12 --group dev", _
           vbCritical, "Concert Remaster Studio v2.0"
    WScript.Quit 1
End If

shell.CurrentDirectory = rootDir
cmd = Chr(34) & runnerExe & Chr(34) & _
      " -m apps.api.launcher --port 8765 --log-file " & Chr(34) & logFile & Chr(34)

' 0 = ventana completamente oculta (sin consola negra), False = sin bloquear WScript
shell.Run cmd, 0, False
