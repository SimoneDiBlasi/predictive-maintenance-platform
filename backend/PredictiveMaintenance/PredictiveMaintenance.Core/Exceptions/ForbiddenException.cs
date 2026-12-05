using System;
using System.Collections.Generic;
using System.Text;

namespace PredictiveMaintenance.Core.Exceptions;

/// <summary>
/// Represents an exception raised when the current user is not allowed to perform an operation.
/// </summary>
public sealed class ForbiddenException : ApplicationException
{
    public ForbiddenException(string message)
        : base(message)
    {
    }
}
