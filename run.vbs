Option Explicit

Dim objShell, objFSO, strDir, strCmd, strArgs, i
Dim arrCandidates, strPython, blnFound, intRet

Set objShell = CreateObject("WScript.Shell")
Set objFSO = CreateObject("Scripting.FileSystemObject")

strDir = objFSO.GetParentFolderName(WScript.ScriptFullName)
objShell.CurrentDirectory = strDir

' Forward command-line arguments if any
strArgs = ""
For i = 0 To WScript.Arguments.Count - 1
    strArgs = strArgs & " """ & WScript.Arguments(i) & """"
Next

' Detect GUI-subsystem Python executable without showing a console window
arrCandidates = Array("pythonw", "pyw")
blnFound = False
strPython = ""

For Each strCmd In arrCandidates
    intRet = objShell.Run("cmd /c where " & strCmd & " >nul 2>nul", 0, True)
    If intRet = 0 Then
        strPython = strCmd
        blnFound = True
        Exit For
    End If
Next

If Not blnFound Then
    MsgBox "Python GUI launcher (pythonw or pyw) was not found in your system PATH." & vbCrLf & _
           "Please install Python 3.10 or higher from https://www.python.org/", _
           vbCritical, "AI Coding Profiler"
    WScript.Quit 1
End If

' Launch GUI application normally (1 = SW_SHOWNORMAL; pythonw/pyw has no console window)
objShell.Run strPython & " """ & strDir & "\run.py""" & strArgs, 1, False
