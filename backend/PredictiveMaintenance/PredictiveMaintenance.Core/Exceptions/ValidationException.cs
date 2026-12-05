using System;
using System.Collections.Generic;
using System.Text;

namespace PredictiveMaintenance.Core.Exceptions;

/// <summary>
/// Represents an exception raised when application validation fails.
/// </summary>
public sealed class ValidationException : ApplicationException
{
    public ValidationException(string message)
        : base(message)
    {
    }
}
