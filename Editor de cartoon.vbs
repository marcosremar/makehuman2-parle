' The cartoon editor by a double click, without a black window.
' It looks for the Python with the libraries, and starts toon_editor.py beside this file. What is missing beyond that is told by the program itself (gui/toon/start.py).
Option Explicit
Const TABS = "people,body,face,worn,play"
Dim shell, files, here, python, place
Set shell = CreateObject("WScript.Shell")
Set files = CreateObject("Scripting.FileSystemObject")
here = files.GetParentFolderName(WScript.ScriptFullName)
python = ""
For Each place In Array(shell.ExpandEnvironmentStrings("%TOON_PYTHON%"), here & "\venv\Scripts\python.exe", _
                        shell.ExpandEnvironmentStrings("%USERPROFILE%") & "\Documents\avatares\piloto-makehuman\venv\Scripts\python.exe")
    If python = "" And files.FileExists(place) Then python = place
Next
If python = "" Then
    MsgBox "N" & ChrW(227) & "o encontrei a pasta venv com o Python do editor, por isso n" & ChrW(227) & "o consigo abrir.", vbExclamation, "Editor de cartoon"
ElseIf Not files.FileExists(here & "\toon_editor.py") Then
    MsgBox "N" & ChrW(227) & "o encontrei o arquivo toon_editor.py: deixe este arquivo na mesma pasta que ele.", vbExclamation, "Editor de cartoon"
Else
    shell.CurrentDirectory = here
    ' 0: the black window of Python stays hidden.
    shell.Run """" & python & """ -u """ & here & "\toon_editor.py"" --own --tabs " & TABS, 0, False
End If
