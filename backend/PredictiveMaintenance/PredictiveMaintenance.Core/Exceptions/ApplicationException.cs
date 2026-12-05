using System;
using System.Collections.Generic;
using System.Text;

namespace PredictiveMaintenance.Core.Exceptions
{
    public class ApplicationException : Exception
    {
        /// <summary>
        /// Initializes a new instance of the <see cref="ApplicationException"/> class.
        /// </summary>
        public ApplicationException(string message)
            : base(message)
        {
        }

        /// <summary>
        /// Initializes a new instance of the <see cref="ApplicationException"/> class.
        /// </summary>
        public ApplicationException(string message, Exception innerException)
            : base(message, innerException)
        {
        }
    }
}
