unit Mem.Regex;

(* The regular expressions memagent uses, under Free Pascal and Delphi.

   Free Pascal: TRegExpr is the RegExpr unit's own class, unchanged.

   Delphi: TRegExpr is the same small API (Create, Expression, ModifierI/M/S, Exec,
   ExecNext, Match/MatchPos/MatchLen, SubExprMatchCount, Replace) on top of
   System.RegularExpressions, with TRegExpr's defaults: "." matches a newline unless
   ModifierS is False, ^ and $ are the ends of the input unless ModifierM is True, and
   Replace with AUseSubstitution expands $0..$99 and ${n}.

   NonAsciiIsWord makes every non-ASCII letter a word character for \w and \b, as in
   Python: under FPC by adding the UTF-8 lead and continuation bytes to WordChars,
   under Delphi with PCRE's UCP verb.

   The patterns stay within what both engines read the same way: no lookaround (FPC
   3.2.2's TRegExpr has none), and \w, \s, \b on ASCII text. *)

{$IFDEF FPC}{$MODE DELPHI}{$ENDIF}{$H+}

interface

{$IFDEF FPC}

uses
  RegExpr;

type
  TRegExpr = RegExpr.TRegExpr;

{$ELSE}

uses
  System.SysUtils, System.RegularExpressions;

type
  TRegExpr = class
  private
    FExpression: string;
    FModifierI, FModifierM, FModifierS, FUnicodeWords: Boolean;
    FRegex: TRegEx;
    FCompiled: Boolean;
    FMatch: TMatch;
    FMatched: Boolean;
    procedure SetExpression(const AValue: string);
    procedure SetModifierI(AValue: Boolean);
    procedure SetModifierM(AValue: Boolean);
    procedure SetModifierS(AValue: Boolean);
    procedure Compile;
    function Group(AIndex: Integer; out AGroup: TGroup): Boolean;
    function GetMatch(AIndex: Integer): string;
    function GetMatchPos(AIndex: Integer): Integer;
    function GetMatchLen(AIndex: Integer): Integer;
    function GetSubExprMatchCount: Integer;
  public
    constructor Create; overload;
    constructor Create(const AExpression: string); overload;
    function Exec(const AInput: string): Boolean;
    function ExecNext: Boolean;
    { every match of the expression in AInput replaced by AReplace; with
      AUseSubstitution, $n and ${n} in AReplace stand for the groups }
    function Replace(const AInput, AReplace: string; AUseSubstitution: Boolean = False): string;
    property Expression: string read FExpression write SetExpression;
    property ModifierI: Boolean read FModifierI write SetModifierI;
    property ModifierM: Boolean read FModifierM write SetModifierM;
    property ModifierS: Boolean read FModifierS write SetModifierS;
    { group AIndex of the last match ('' when it did not take part; 0 is the whole match) }
    property Match[AIndex: Integer]: string read GetMatch;
    { 1-based, -1 when the group did not take part }
    property MatchPos[AIndex: Integer]: Integer read GetMatchPos;
    property MatchLen[AIndex: Integer]: Integer read GetMatchLen;
    { the highest group that took part in the last match; -1 without a match }
    property SubExprMatchCount: Integer read GetSubExprMatchCount;
  end;

{$ENDIF}

{ \w and \b treat non-ASCII letters (such as "é") as part of a word }
procedure NonAsciiIsWord(R: TRegExpr);

implementation

{$IFDEF FPC}

procedure NonAsciiIsWord(R: TRegExpr);
var
  C: Char;
  LExtra: string;
begin
  { UTF-8 lead and continuation bytes }
  LExtra := '';
  for C := #128 to #255 do
    LExtra := LExtra + C;
  R.WordChars := RegExprWordChars + LExtra;
end;

{$ELSE}

procedure NonAsciiIsWord(R: TRegExpr);
begin
  R.FUnicodeWords := True;
  R.FCompiled := False;
end;

constructor TRegExpr.Create;
begin
  inherited Create;
  FModifierS := True;   { TRegExpr's default }
end;

constructor TRegExpr.Create(const AExpression: string);
begin
  Create;
  FExpression := AExpression;
end;

procedure TRegExpr.SetExpression(const AValue: string);
begin
  FExpression := AValue;
  FCompiled := False;
end;

procedure TRegExpr.SetModifierI(AValue: Boolean);
begin
  FModifierI := AValue;
  FCompiled := False;
end;

procedure TRegExpr.SetModifierM(AValue: Boolean);
begin
  FModifierM := AValue;
  FCompiled := False;
end;

procedure TRegExpr.SetModifierS(AValue: Boolean);
begin
  FModifierS := AValue;
  FCompiled := False;
end;

procedure TRegExpr.Compile;
var
  LOptions: TRegExOptions;
begin
  if FCompiled then
    Exit;
  LOptions := [];
  if FModifierI then
    Include(LOptions, roIgnoreCase);
  if FModifierM then
    Include(LOptions, roMultiLine);
  if FModifierS then
    Include(LOptions, roSingleLine);
  if FUnicodeWords then
    FRegex := TRegEx.Create('(' + '*UCP)' + FExpression, LOptions)   { split: a skipping scanner reads a bare (* as a comment }
  else
    FRegex := TRegEx.Create(FExpression, LOptions);
  FCompiled := True;
end;

function TRegExpr.Exec(const AInput: string): Boolean;
begin
  Compile;
  FMatch := FRegex.Match(AInput);
  FMatched := FMatch.Success;
  Result := FMatched;
end;

function TRegExpr.ExecNext: Boolean;
begin
  if not FMatched then
    Exit(False);
  FMatch := FMatch.NextMatch;
  FMatched := FMatch.Success;
  Result := FMatched;
end;

function TRegExpr.Group(AIndex: Integer; out AGroup: TGroup): Boolean;
begin
  Result := FMatched and (AIndex >= 0) and (AIndex < FMatch.Groups.Count);
  if Result then
  begin
    AGroup := FMatch.Groups[AIndex];
    Result := AGroup.Success;
  end;
end;

function TRegExpr.GetMatch(AIndex: Integer): string;
var
  G: TGroup;
begin
  if Group(AIndex, G) then
    Result := G.Value
  else
    Result := '';
end;

function TRegExpr.GetMatchPos(AIndex: Integer): Integer;
var
  G: TGroup;
begin
  if Group(AIndex, G) then
    Result := G.Index
  else
    Result := -1;
end;

function TRegExpr.GetMatchLen(AIndex: Integer): Integer;
var
  G: TGroup;
begin
  if Group(AIndex, G) then
    Result := G.Length
  else
    Result := -1;
end;

function TRegExpr.GetSubExprMatchCount: Integer;
var
  G: TGroup;
begin
  if not FMatched then
    Exit(-1);
  Result := FMatch.Groups.Count - 1;
  while (Result > 0) and not Group(Result, G) do
    Dec(Result);
end;

function TRegExpr.Replace(const AInput, AReplace: string; AUseSubstitution: Boolean): string;
var
  LOut: TStringBuilder;
  LLast: Integer;
  M: TMatch;

  procedure Substitute;
  var
    I, N, LEnd: Integer;
    G: TGroup;
  begin
    I := 1;
    while I <= Length(AReplace) do
    begin
      if (AReplace[I] = '$') and (I < Length(AReplace)) then
      begin
        N := -1;
        LEnd := I;
        if CharInSet(AReplace[I + 1], ['0'..'9']) then
        begin
          N := Ord(AReplace[I + 1]) - Ord('0');
          LEnd := I + 1;
          if (I + 2 <= Length(AReplace)) and CharInSet(AReplace[I + 2], ['0'..'9']) and
             (N * 10 + Ord(AReplace[I + 2]) - Ord('0') < M.Groups.Count) then
          begin
            N := N * 10 + Ord(AReplace[I + 2]) - Ord('0');
            LEnd := I + 2;
          end;
        end
        else if (AReplace[I + 1] = '{') and (Pos('}', AReplace, I + 2) > 0) then
        begin
          LEnd := Pos('}', AReplace, I + 2);
          N := StrToIntDef(Copy(AReplace, I + 2, LEnd - I - 2), -1);
          if N < 0 then
            LEnd := I;
        end;
        if N >= 0 then
        begin
          if (N < M.Groups.Count) then
          begin
            G := M.Groups[N];
            if G.Success then
              LOut.Append(G.Value);
          end;
          I := LEnd + 1;
          Continue;
        end;
      end;
      LOut.Append(AReplace[I]);
      Inc(I);
    end;
  end;

begin
  Compile;
  LOut := TStringBuilder.Create;
  try
    LLast := 1;
    M := FRegex.Match(AInput);
    while M.Success do
    begin
      LOut.Append(Copy(AInput, LLast, M.Index - LLast));
      if AUseSubstitution then
        Substitute
      else
        LOut.Append(AReplace);
      LLast := M.Index + M.Length;
      M := M.NextMatch;
    end;
    LOut.Append(Copy(AInput, LLast, MaxInt));
    Result := LOut.ToString;
  finally
    LOut.Free;
  end;
end;

{$ENDIF}

end.
